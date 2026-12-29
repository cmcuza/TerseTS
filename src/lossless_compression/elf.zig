// Copyright 2026 TerseTS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Implementation of the Elf lossless floating-point time series compression method.
//! The method is described in:
//! Li et al., "Elf: Erasing-based Lossless Floating-Point Compression", VLDB 2023.
//! https://doi.org/10.14778/3587136.3587149
//! The bit-level layout, decimal-precision tables, and recovery formulas follow the authors'
//! reference Java implementation in the ELF repository: https://github.com/Spatio-Temporal-Lab/elf.

const std = @import("std");
const math = std.math;
const mem = std.mem;
const testing = std.testing;
const ArrayList = std.ArrayList;
const Allocator = mem.Allocator;

const tersets = @import("../tersets.zig");
const configuration = @import("../configuration.zig");
const shared_functions = @import("../utilities/shared_functions.zig");
const shared_structs = @import("../utilities/shared_structs.zig");
const tester = @import("../tester.zig");

const Error = tersets.Error;
const Method = tersets.Method;

// Terms from the Elf paper (Theorem 3), defined once so later comments can stay short:
//   alpha                - decimal digits after the point.
//   beta                 - count of significant decimal digits.
//   beta_star            - beta stored per value in 4 bits; 0 is a sentinel for the
//                          exact negative-power-of-ten case (see `restorer`).
//   value_prime          - the value after `eraser` clears the low "noise" mantissa bits.
//   significand position - power-of-ten place of the most significant decimal digit.
//   f(alpha)             - binary bits needed for alpha decimal digits = ceil(alpha*log2(10)).
//   g(alpha)             - mantissa cut point = f(alpha) + exponent - 1023.

/// Compress `uncompressed_values` into `compressed_values` using Elf's eraser and XOR pipeline,
/// allocating with `allocator`. `method_configuration` must be empty (`{}`), otherwise
/// `Error.InvalidConfiguration` is returned. `uncompressed_values` must not be empty;
/// `tersets.compress` guarantees this. On success `compressed_values` holds
/// `[first_value: f64][bit stream][end-of-stream marker]`.
pub fn compress(
    allocator: Allocator,
    uncompressed_values: []const f64,
    compressed_values: *ArrayList(u8),
    method_configuration: []const u8,
) Error!void {
    _ = try configuration.parse(
        allocator,
        configuration.EmptyConfiguration,
        method_configuration,
    );

    // The first value has nothing to XOR against, so it is stored raw.
    const first_value = uncompressed_values[0];
    try shared_functions.appendValue(allocator, f64, first_value, compressed_values);

    var xor_state = shared_structs.XorState{
        .stored_value_prime = @bitCast(first_value),
        .stored_leading_zeros = null,
        .stored_trailing_zeros = null,
    };

    var bit_writer = try shared_structs.BulkBitWriter.init(allocator, compressed_values);

    for (uncompressed_values[1..]) |value| {
        const value_prime_bits = try eraser(&bit_writer, value);
        try shared_functions.xorCompress(&bit_writer, value_prime_bits, &xor_state);
    }

    // The end marker tells the decoder where to stop; flushed padding bits are never read.
    try shared_functions.writeElfEndMarker(&bit_writer, 0, 1);
    try bit_writer.flushBits();
}

/// Decompress an Elf `compressed_values` stream into `decompressed_values`, allocating with
/// `allocator`. The stream must start with the raw `[first_value: f64]` written by `compress`;
/// malformed or truncated input returns `Error.CorruptedCompressedData`.
pub fn decompress(
    allocator: Allocator,
    compressed_values: []const u8,
    decompressed_values: *ArrayList(f64),
) Error!void {
    var offset: usize = 0;

    // The stream starts with the raw 8-byte first value.
    if (compressed_values.len < 8) return Error.CorruptedCompressedData;

    const first_value = try shared_functions.readOffsetValue(f64, compressed_values, &offset);
    try decompressed_values.append(allocator, first_value);

    var xor_state = shared_structs.XorState{
        .stored_value_prime = @bitCast(first_value),
        .stored_leading_zeros = null,
        .stored_trailing_zeros = null,
    };

    var bit_reader = shared_structs.BulkBitReader.init(compressed_values[offset..]);

    while (true) {
        // `eraser` marker dispatch:
        //   "0"     (1 bit)  -> no erase.
        //   "1"+beta_star  (5 bits) -> erase, read beta_star (4 bits).
        const marker_bit = bit_reader.readBitsNoEof(u1, 1) catch
            return Error.CorruptedCompressedData;

        if (marker_bit == 0) {
            // No erase: value_prime equals the value here, so xorDecompress returns it directly (no
            // restore). A null result is the end-of-stream marker, so decoding stops here.
            const value_bits = (try shared_functions.xorDecompress(&bit_reader, &xor_state)) orelse
                break;
            try decompressed_values.append(allocator, @bitCast(value_bits));
            continue;
        }

        // Erase: read beta_star, then restore the original value.
        // The end-of-stream marker only appears on the no-erase path, so a null here means
        // corruption.
        const beta_star = bit_reader.readBitsNoEof(u8, 4) catch
            return Error.CorruptedCompressedData;
        const value_prime_bits = (try shared_functions.xorDecompress(
            &bit_reader,
            &xor_state,
        )) orelse
            return Error.CorruptedCompressedData;
        const value = try shared_functions.restorer(@bitCast(value_prime_bits), beta_star);
        try decompressed_values.append(allocator, value);
    }
}

/// Return how many significant decimal digits represent `value_abs` exactly, given that its
/// leading digit sits at `significand_position`. Returns `maximum_significant_digits` when there
/// is no short exact form.
fn getSignificantCount(value_abs: f64, significand_position: i16) u8 {
    // Smallest power-of-ten exponent worth trying: for `value_abs >= 1`, start at `exponent = 1`;
    // for `value_abs < 1`, start at `exponent = -significand_position` so the leading digit lands
    // in the ones place.
    var exponent: i32 = if (significand_position >= 0) 1 else -@as(i32, significand_position);

    var scaled: f64 = undefined;
    var scaled_int: i64 = undefined;

    // Increase the exponent until `value_abs * 10^exponent` is an exact integer, i.e. until every
    // significant digit has been shifted left of the decimal point.
    var iterations: u8 = 0;
    while (true) : (iterations += 1) {
        scaled = value_abs * shared_functions.getPositivePowerOfTen(exponent);
        // Check the bound before @intFromFloat: a value >= 2^63 would trap the cast.
        if (iterations >= shared_structs.maximum_scale_iterations or
            scaled >= shared_structs.maximum_safe_int_float)
        {
            return shared_structs.maximum_significant_digits;
        }
        scaled_int = @intFromFloat(scaled);
        if (@as(f64, @floatFromInt(scaled_int)) == scaled) break;
        exponent += 1;
    }

    // Confirm the scaling is exactly reversible. If `value_abs * 10^exponent` only "looked"
    // integral due to rounding in the multiply, dividing back out won't recover `value_abs` -
    // meaning there is no short exact form.
    if (scaled / shared_functions.getPositivePowerOfTen(exponent) != value_abs)
        return shared_structs.maximum_significant_digits;

    const significant_count = @as(i32, significand_position) + exponent + 1;
    return @intCast(
        @max(0, @min(significant_count, @as(i32, shared_structs.maximum_significant_digits))),
    );
}

/// Return the `alpha` and `beta_star` that `eraser` needs for `value_abs`. `beta_star` is the
/// significant-digit count, except that 0 is reserved as the exact-negative-power-of-ten sentinel.
fn computeAlphaAndBetaStar(value_abs: f64) struct { alpha: i32, beta_star: u8 } {
    const significand_info = shared_functions.significandPosition(value_abs);
    const beta = getSignificantCount(value_abs, significand_info.position);
    const alpha: i32 = @as(i32, beta) - @as(i32, significand_info.position) - 1;
    const beta_star: u8 = if (significand_info.is_negative_power_of_ten) 0 else beta;
    return .{ .alpha = alpha, .beta_star = beta_star };
}

/// Write the prefix marker for `value` to `bit_writer` ("0" for no erase, "1" plus beta_star for
/// erase) and return the value_prime bits for `xorCompress`. Implements the paper's Eraser.
fn eraser(
    bit_writer: *shared_structs.BulkBitWriter,
    value: f64,
) Error!u64 {
    const value_bits: u64 = @bitCast(value);

    // Zero, infinities and NaN have no decimal form to erase; pass their bits through.
    if (value == 0.0 or math.isInf(value) or math.isNan(value)) {
        try bit_writer.writeBits(@as(u1, 0), 1);
        return value_bits;
    }

    const alpha_beta_star = computeAlphaAndBetaStar(@abs(value));

    // No-erase when alpha falls outside f_alpha_table's range: alpha < 0 means the magnitude is too
    // large to hold erasable digits (beta capped at 17), and alpha >= 21 is beyond the table (tiny
    // or subnormal values). Ordinary integers pass here and no-erase below via the delta == 0
    // check.
    if (alpha_beta_star.alpha < 0 or alpha_beta_star.alpha >= shared_structs.f_alpha_table.len) {
        try bit_writer.writeBits(@as(u1, 0), 1);
        return value_bits;
    }

    // Mantissa bits below g(alpha) are binary noise: not needed to represent the value exactly.
    const shifted_bits = value_bits >> shared_structs.mantissa_bits;
    const biased_exponent = shifted_bits & shared_structs.exponent_mask;
    const exponent: i32 = @intCast(biased_exponent);
    const f_alpha = shared_functions.getFAlpha(alpha_beta_star.alpha);
    const g_alpha: i32 = f_alpha + exponent - shared_structs.exponent_bias;
    const erase_bits: i32 = @as(i32, shared_structs.mantissa_bits) - g_alpha;

    // At most 4 bits saved does not pay for the 5-bit erase prefix, and 64 or more would
    // overflow the shift below.
    if (erase_bits <= 4 or erase_bits >= 64) {
        try bit_writer.writeBits(@as(u1, 0), 1);
        return value_bits;
    }

    // If none of those low bits are set, erasing changes nothing, so skip the 4-bit prefix.
    const shift: u6 = @intCast(erase_bits);
    const mask: u64 = @as(u64, 0xffffffffffffffff) << shift;
    const delta: u64 = (~mask) & value_bits;
    if (delta == 0) {
        try bit_writer.writeBits(@as(u1, 0), 1);
        return value_bits;
    }

    // The `erase_bits > 4` test above bounds beta at 15, so beta_star fits the 4-bit field.
    // The narrowing cast traps instead of dropping high bits if that bound ever stops holding.
    try bit_writer.writeBits(@as(u1, 1), 1);
    try bit_writer.writeBits(@as(u4, @intCast(alpha_beta_star.beta_star)), 4);
    return mask & value_bits;
}

test "elf roundtrips generated values across all distributions" {
    const allocator = testing.allocator;

    // Elf is bitwise lossless, so it must recover any f64 input - including unbounded
    // random values, NaN payloads, and infinities. Test every distribution the tester offers.
    const data_distributions = &[_]tester.DataDistribution{
        .TightlyBoundedRandomValues,
        .LinearFunctions,
        .QuadraticFunctions,
        .ExponentialFunctions,
        .PowerFunctions,
        .SqrtFunctions,
        .BoundedRandomValues,
        .SinusoidalFunction,
        .MixedBoundedValuesFunctions,
        .FiniteRandomValues,
        .RandomValuesWithNansAndInfinities,
        .LinearFunctionsWithNansAndInfinities,
        .BoundedRandomValuesWithNansAndInfinities,
        .SinusoidalFunctionWithNansAndInfinities,
    };

    try tester.testLosslessMethod(
        allocator,
        Method.Elf,
        data_distributions,
    );
}

test "elf roundtrips two values" {
    // Two values exercise exactly one `eraser`+`xorCompress` marker right after the first raw
    // value.
    const uncompressed_values = &[_]f64{ 3.5, 9.0 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf roundtrips repeated values" {
    // Repeated values exercise `xorCompress` case 01 (xor = 0) after the first raw value.
    const uncompressed_values = &[_]f64{ 7.25, 7.25, 7.25, 7.25, 7.25 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf roundtrips changing values" {
    // Changing values cover bucket transitions, bucket reuse, and meaningful-bit paths.
    const uncompressed_values = &[_]f64{ 100.0, 100.01, 100.02, 99.99, -3.5, 0.0, 2048.125 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf roundtrips special floating-point values" {
    // Special values route through the no-erase path (marker 0) and preserve raw bits.
    // We keep NaN payload bits intact (no canonicalization).
    // The non-canonical NaN below exercises payload preservation explicitly.
    const payload_nan: f64 = @bitCast(@as(u64, 0x7ff8000000000001));
    const uncompressed_values = &[_]f64{
        1.0,
        math.nan(f64),
        payload_nan,
        math.inf(f64),
        -math.inf(f64),
        math.floatMax(f64),
        -math.floatMax(f64),
    };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf roundtrips edge floats" {
    // +0.0 and -0.0 compare numerically equal but differ in the sign bit, so only a
    // bitwise codec preserves them. Subnormals use a distinct exponent encoding, and
    // `nextAfter` pairs produce the smallest possible XOR - exercising the maximum
    // leading-zeros bucket path.
    const uncompressed_values = &[_]f64{
        0.0,
        -0.0,
        math.floatMin(f64),
        math.floatTrueMin(f64),
        1.0,
        math.nextAfter(f64, 1.0, math.inf(f64)),
        math.nextAfter(f64, 1.0, -math.inf(f64)),
    };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf roundtrips decimal-originated values" {
    // Sensor-style values with limited decimal precision exercise the erase path
    // (beta_star in [1, 4]) plus the pow10 corner case. Every value writes a fresh beta_star -
    // the paper version doesn't reuse beta_star across consecutive same-precision values.
    const uncompressed_values = &[_]f64{ 0.1, 3.17, 2.5, 100.01, 0.001, -42.42, 1e-5, 0.5 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf roundtrips pow10 boundary values" {
    // Negative powers of 10 trigger the corner case where the significand position shifts during
    // erasure. Encoder writes the beta_star = 0 sentinel; decoder uses the `getNegativePowerOfTen`
    // restore formula.
    const uncompressed_values = &[_]f64{ 0.1, 0.01, 0.001, 0.0001, 0.00001 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf roundtrips integer values" {
    // Integer-valued floats have alpha = beta - significand_position - 1 <= 0, routed to no-erase.
    // Verifies the alpha < 0 guard in `eraser` doesn't break integer round-trips.
    const uncompressed_values = &[_]f64{ 0.0, 1.0, 10.0, 100.0, 1000.0, 1e10 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf compresses repeated values below raw size" {
    // A constant signal maximally exercises `xorCompress` case 01 (xor = 0):
    // every repeat is at most 1 + 2 = 3 bits. Output must be far smaller than the raw f64 array.
    const allocator = testing.allocator;

    var uncompressed_values: [500]f64 = undefined;
    @memset(&uncompressed_values, 42.0);

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    try compress(allocator, &uncompressed_values, &compressed_values, "{}");

    try testing.expect(compressed_values.items.len < uncompressed_values.len * @sizeOf(f64));
}

test "elf compresses decimal data below raw size" {
    // Sensor-style values with consistent 2-decimal precision exercise the eraser
    // sweet spot - even without beta_star reuse, the erased mantissa noise shrinks XOR
    // outputs enough to fit under the raw byte size.
    const allocator = testing.allocator;

    var uncompressed_values: [500]f64 = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    for (&uncompressed_values) |*value| {
        // Generate values like 53.27, 91.04, ... - bounded with exactly 2 decimal places.
        value.* = @floor(rand.float(f64) * 10000.0) / 100.0;
    }

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    try compress(allocator, &uncompressed_values, &compressed_values, "{}");

    try testing.expect(compressed_values.items.len < uncompressed_values.len * @sizeOf(f64));
}

test "elf rejects corrupted compressed data" {
    const allocator = testing.allocator;
    // A mix of erased and no-erase values so the stream covers all four `xorCompress` cases.
    const uncompressed_values = &[_]f64{ 100.01, 100.02, 0.001, 42.0, -3.5, 100.02, 1e10 };

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    try compress(allocator, uncompressed_values, &compressed_values, "{}");

    var decompressed_values = ArrayList(f64).empty;
    defer decompressed_values.deinit(allocator);

    // Shorter than the raw first value.
    try testing.expectError(
        Error.CorruptedCompressedData,
        decompress(allocator, compressed_values.items[0..4], &decompressed_values),
    );

    // The first value alone: the bit stream cannot hold the end-of-stream marker.
    decompressed_values.clearRetainingCapacity();
    try testing.expectError(
        Error.CorruptedCompressedData,
        decompress(allocator, compressed_values.items[0..8], &decompressed_values),
    );

    // Every truncation of the bit stream must report an error rather than trap.
    for (9..compressed_values.items.len) |length| {
        decompressed_values.clearRetainingCapacity();
        try testing.expectError(
            Error.CorruptedCompressedData,
            decompress(allocator, compressed_values.items[0..length], &decompressed_values),
        );
    }

    // Flipping any single bit must error or decode, never trap.
    for (8..compressed_values.items.len) |index| {
        for (0..8) |bit| {
            var corrupted = try allocator.dupe(u8, compressed_values.items);
            defer allocator.free(corrupted);
            corrupted[index] ^= @as(u8, 1) << @intCast(bit);

            decompressed_values.clearRetainingCapacity();
            _ = decompress(allocator, corrupted, &decompressed_values) catch continue;
        }
    }
}

test "check elf configuration parsing" {
    // Elf takes no parameters: an empty configuration must parse, and a configuration
    // carrying unexpected fields must be rejected with InvalidConfiguration.
    const allocator = testing.allocator;
    const uncompressed_values = &[_]f64{ 1.0, 2.0, 3.0 };

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    // An empty configuration is valid.
    try compress(allocator, uncompressed_values, &compressed_values, "{}");

    // A configuration with unexpected fields is rejected.
    const invalid_configuration = "{ \"abs_error_bound\": 0.1 }";
    try testing.expectError(
        Error.InvalidConfiguration,
        compress(allocator, uncompressed_values, &compressed_values, invalid_configuration),
    );
}
