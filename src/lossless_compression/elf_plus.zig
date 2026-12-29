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

//! Implementation of the Elf+ lossless floating-point time series compression method.
//! Elf is described in:
//! Li et al., "Elf: Erasing-based Lossless Floating-Point Compression", VLDB 2023.
//! https://doi.org/10.14778/3587136.3587149
//!
//! Elf+ is the enhanced version of Elf maintained on the `dev` branch of the authors'
//! reference implementation at https://github.com/Spatio-Temporal-Lab/elf (under review for
//! VLDBJ, and the variant the reference README recommends over the paper version for both
//! ratio and speed). On top of the VLDB 2023 algorithm it adds beta_star state reuse (saving
//! bits when the decimal-significand count stays constant across consecutive values) and
//! lookup-table-driven beta computation.
//!
//! Like Elf, the method erases the noise bits a decimal value (e.g. 23.45) carries in its
//! binary mantissa, producing a near-equal value_prime with many trailing zeros. value_prime is
//! then XOR-encoded against the previous value_prime (four cases by leading/trailing-zero
//! buckets); the decoder recovers the value from value_prime by rounding up to beta_star decimal
//! digits.
//!
//! The markers, XOR cases, decimal tables, and recovery formulas follow the authors' reference
//! Java implementation. TerseTS differs from it in four ways:
//! - The first value is stored as a raw `f64`, which is simpler than the reference's encoding by
//!   trailing-zero count.
//! - The end of the stream is an XOR header that no value produces. The reference writes NaN as
//!   the terminator, so it cannot also store every NaN.
//! - NaN payload bits are kept, where the reference replaces them, because Elf+ is lossless.
//! - A value is erased only if restoring it returns the same bits, to stay lossless when the
//!   digit search is off by rounding.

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

/// Compress `uncompressed_values` into `compressed_values` using Elf+'s `eraser` and the Elf
/// family's XOR encoding, allocating with `allocator`. `method_configuration` must be empty
/// (`{}`), otherwise `Error.InvalidConfiguration` is returned. `uncompressed_values` must not be
/// empty; `tersets.compress` guarantees this. On success `compressed_values` holds
/// `[first_value: f64][bit stream][end-of-stream marker]`, where each value is an eraser marker
/// (1, 2, or 6 bits) followed by the XOR encoding of value_prime.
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

    const first_value = uncompressed_values[0];
    try shared_functions.appendValue(allocator, f64, first_value, compressed_values);

    // beta_star reuse state: the beta_star of the most recent erased value, threaded across
    // values so a value with matching precision can be encoded with the 1-bit reuse marker.
    var last_beta_star: ?u8 = null;
    var xor_state = shared_structs.XorState{
        .stored_value_prime = @bitCast(first_value),
        .stored_leading_zeros = null,
        .stored_trailing_zeros = null,
    };

    var bit_writer = try shared_structs.BulkBitWriter.init(allocator, compressed_values);

    for (uncompressed_values[1..]) |value| {
        const erase_result = try eraser(&bit_writer, value, last_beta_star);
        last_beta_star = erase_result.new_last_beta_star;
        try shared_functions.xorCompress(&bit_writer, erase_result.value_prime_bits, &xor_state);
    }

    // The end marker tells the decoder where to stop; flushed padding bits are never read.
    try shared_functions.writeElfEndMarker(&bit_writer, 0b10, 2);
    try bit_writer.flushBits();
}

/// Decompress an Elf+-encoded `compressed_values` stream into `decompressed_values`, allocating
/// with `allocator`. The stream must start with the raw `[first_value: f64]` written by
/// `compress`; malformed or truncated input returns `Error.CorruptedCompressedData`.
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

    var last_beta_star: ?u8 = null;
    var xor_state = shared_structs.XorState{
        .stored_value_prime = @bitCast(first_value),
        .stored_leading_zeros = null,
        .stored_trailing_zeros = null,
    };

    var bit_reader = shared_structs.BulkBitReader.init(compressed_values[offset..]);

    while (true) {
        // `eraser` marker dispatch:
        //   "0"          (1 bit)   -> erase, beta_star reused from previous erased value.
        //   "10"         (2 bits)  -> no erase; also starts the end-of-stream marker.
        //   "11"+beta_star (6 bits) -> erase, new beta_star (4 bits follow the 2-bit marker).
        const first_marker_bit = bit_reader.readBitsNoEof(u1, 1) catch
            return Error.CorruptedCompressedData;

        if (first_marker_bit == 0) {
            // Reuse requires a previously-written beta_star; the encoder only emits this case
            // after a case-11 has set one.
            const beta_star = last_beta_star orelse return Error.CorruptedCompressedData;
            const value_prime_bits = (try shared_functions.xorDecompress(
                &bit_reader,
                &xor_state,
            )) orelse
                return Error.CorruptedCompressedData;
            const value = try shared_functions.restorer(@bitCast(value_prime_bits), beta_star);
            try decompressed_values.append(allocator, value);
            continue;
        }

        const second_marker_bit = bit_reader.readBitsNoEof(u1, 1) catch
            return Error.CorruptedCompressedData;

        if (second_marker_bit == 0) {
            // No erase: value_prime equals the value here, so xorDecompress returns it directly
            // (no restore). A null result is the end-of-stream marker, so decoding stops here.
            const value_bits = (try shared_functions.xorDecompress(&bit_reader, &xor_state)) orelse
                break;
            try decompressed_values.append(allocator, @bitCast(value_bits));
            continue;
        }

        // Erase with new beta_star: read beta_star, update state, then restore the original value.
        const new_beta_star = bit_reader.readBitsNoEof(u8, 4) catch
            return Error.CorruptedCompressedData;
        last_beta_star = new_beta_star;
        const value_prime_bits = (try shared_functions.xorDecompress(
            &bit_reader,
            &xor_state,
        )) orelse
            return Error.CorruptedCompressedData;
        const value = try shared_functions.restorer(@bitCast(value_prime_bits), new_beta_star);
        try decompressed_values.append(allocator, value);
    }
}

/// Return the significant decimal digits of `value_abs`, whose leading digit is at
/// `significand_position`, or 17 if it has no short exact form. `last_beta_star`, the previous
/// erased value's beta_star or null, only picks where the search starts.
fn getSignificantCount(value_abs: f64, significand_position: i16, last_beta_star: ?u8) u8 {
    // Never start where `value_abs * 10^exponent` can reach 2^53: every f64 there is an integer,
    // so digits would be dropped.
    var exponent: i32 = if (last_beta_star) |previous_beta_star|
        (if (previous_beta_star != 0)
            @as(i32, previous_beta_star) - @as(i32, significand_position) - 1
        else if (significand_position >= 0) 1 else -@as(i32, significand_position))
    else if (significand_position >= 0) 1 else -@as(i32, significand_position);

    // Very large values give a negative start, which the power lookup cannot take.
    if (exponent < 1) exponent = 1;

    var scaled: f64 = undefined;
    var scaled_int: i64 = undefined;

    // Increase the exponent until `value_abs * 10^exponent` is an integer.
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

    // A product that is an integer only through rounding does not divide back to `value_abs`.
    if (scaled / shared_functions.getPositivePowerOfTen(exponent) != value_abs)
        return shared_structs.maximum_significant_digits;

    // The seed can overshoot, so strip trailing zeros: 5.20 has 2 digits, not 3.
    while (exponent > 0 and @rem(scaled_int, 10) == 0) {
        exponent -= 1;
        scaled_int = @divTrunc(scaled_int, 10);
    }

    const significant_count = @as(i32, significand_position) + exponent + 1;
    return @intCast(
        @max(0, @min(significant_count, @as(i32, shared_structs.maximum_significant_digits))),
    );
}

/// Return `alpha`, the decimal places of `value_abs`, and `beta_star`, its significant digits or 0
/// for an exact negative power of ten. `last_beta_star` is passed to `getSignificantCount`.
fn computeAlphaAndBetaStar(
    value_abs: f64,
    last_beta_star: ?u8,
) struct { alpha: i32, beta_star: u8 } {
    const significand_info = shared_functions.significandPosition(value_abs);
    const beta = getSignificantCount(value_abs, significand_info.position, last_beta_star);
    const alpha: i32 = @as(i32, beta) - @as(i32, significand_info.position) - 1;
    const beta_star: u8 = if (significand_info.is_negative_power_of_ten) 0 else beta;
    return .{ .alpha = alpha, .beta_star = beta_star };
}

/// Write the marker for `value` with `bit_writer`: "0" to erase reusing `last_beta_star`, "10" to
/// keep the value, or "11" plus a new beta_star to erase. Returns the value_prime bits to
/// XOR-encode and the beta_star the next value may reuse.
fn eraser(
    bit_writer: *shared_structs.BulkBitWriter,
    value: f64,
    last_beta_star: ?u8,
) Error!struct { value_prime_bits: u64, new_last_beta_star: ?u8 } {
    const value_bits: u64 = @bitCast(value);

    // Zero, infinities and NaN have no decimal form to erase.
    if (value == 0.0 or math.isInf(value) or math.isNan(value)) {
        try bit_writer.writeBits(@as(u2, 0b10), 2);
        return .{ .value_prime_bits = value_bits, .new_last_beta_star = last_beta_star };
    }

    const value_abs = @abs(value);
    const alpha_beta_star = computeAlphaAndBetaStar(value_abs, last_beta_star);

    // alpha is negative for very large values and past the table for very small ones.
    if (alpha_beta_star.alpha < 0 or alpha_beta_star.alpha >= shared_structs.f_alpha_table.len) {
        try bit_writer.writeBits(@as(u2, 0b10), 2);
        return .{ .value_prime_bits = value_bits, .new_last_beta_star = last_beta_star };
    }
    // beta_star is encoded in 4 bits; values > 15 are not representable on the erase path.
    if (alpha_beta_star.beta_star > 15) {
        try bit_writer.writeBits(@as(u2, 0b10), 2);
        return .{ .value_prime_bits = value_bits, .new_last_beta_star = last_beta_star };
    }

    // Mantissa bits below g(alpha) are not needed to represent the decimal value.
    const shifted_bits = value_bits >> shared_structs.mantissa_bits;
    const biased_exponent = shifted_bits & shared_structs.exponent_mask;
    const exponent: i32 = @intCast(biased_exponent);
    const f_alpha = shared_functions.getFAlpha(alpha_beta_star.alpha);
    const g_alpha: i32 = f_alpha + exponent - shared_structs.exponent_bias;
    const erase_bits: i32 = @as(i32, shared_structs.mantissa_bits) - g_alpha;

    // At most 4 bits saved does not pay for the marker, and 64 or more cannot be shifted.
    if (erase_bits <= 4 or erase_bits >= shared_structs.bits_per_value) {
        try bit_writer.writeBits(@as(u2, 0b10), 2);
        return .{ .value_prime_bits = value_bits, .new_last_beta_star = last_beta_star };
    }

    // Keep the value if the bits to erase are already zero.
    const shift: u6 = @intCast(erase_bits);
    const mask: u64 = @as(u64, 0xffffffffffffffff) << shift;
    const delta: u64 = (~mask) & value_bits;
    if (delta == 0) {
        try bit_writer.writeBits(@as(u2, 0b10), 2);
        return .{ .value_prime_bits = value_bits, .new_last_beta_star = last_beta_star };
    }

    const value_prime_bits: u64 = mask & value_bits;

    // Rounding in `value * 10^k` can make beta_star too small, so erase only when the restorer
    // accepts value_prime and returns the exact bits.
    const restored: ?f64 = shared_functions.restorer(
        @bitCast(value_prime_bits),
        alpha_beta_star.beta_star,
    ) catch null;
    if (restored == null or @as(u64, @bitCast(restored.?)) != value_bits) {
        try bit_writer.writeBits(@as(u2, 0b10), 2);
        return .{ .value_prime_bits = value_bits, .new_last_beta_star = last_beta_star };
    }

    if (last_beta_star) |previous_beta_star| {
        if (previous_beta_star == alpha_beta_star.beta_star) {
            try bit_writer.writeBits(@as(u1, 0), 1);
            return .{ .value_prime_bits = value_prime_bits, .new_last_beta_star = last_beta_star };
        }
    }

    try bit_writer.writeBits(@as(u2, 0b11), 2);
    try bit_writer.writeBits(alpha_beta_star.beta_star, 4);
    return .{
        .value_prime_bits = value_prime_bits,
        .new_last_beta_star = alpha_beta_star.beta_star,
    };
}

test "elf_plus roundtrips generated values across all distributions" {
    const allocator = testing.allocator;

    // Elf+ is lossless, so every distribution must round-trip.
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
        Method.ElfPlus,
        data_distributions,
    );
}

test "elf_plus roundtrips single value" {
    // A single value stores only the first raw value plus the end-of-stream marker.
    const uncompressed_values = &[_]f64{42.5};

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf_plus roundtrips two values" {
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

test "elf_plus roundtrips repeated values" {
    // Repeated values exercise `xorCompress` case 01 (xor = 0) after the first raw value.
    const uncompressed_values = &[_]f64{ 7.25, 7.25, 7.25, 7.25, 7.25 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf_plus roundtrips changing values" {
    // Changing values cover bucket transitions, bucket reuse, and meaningful-bit paths.
    const uncompressed_values = &[_]f64{ 100.0, 100.01, 100.02, 99.99, -3.5, 0.0, 2048.125 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf_plus roundtrips special floating-point values" {
    // Special values route through the no-erase path (marker 10) and preserve raw bits.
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

test "elf_plus roundtrips edge floats" {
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

test "elf_plus roundtrips decimal-originated values" {
    // Sensor-style values with limited decimal precision exercise the erase path
    // (beta_star in [1, 4]) plus the pow10 corner case.
    const uncompressed_values = &[_]f64{ 0.1, 3.17, 2.5, 100.01, 0.001, -42.42, 1e-5, 0.5 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf_plus roundtrips beta_star state reuse" {
    // Ten values all with two decimal places (beta_star = 3 or 4). Once the encoder writes the
    // first one via case 11, every subsequent one with matching beta_star uses the 1-bit case 0.
    const uncompressed_values = &[_]f64{
        1.23,
        4.56,
        7.89,
        2.34,
        5.67,
        8.90,
        1.11,
        2.22,
        3.33,
        4.44,
    };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf_plus roundtrips beta_star transitions" {
    // Each value has a different decimal place count, forcing case 11 (new beta_star) every
    // time - exercises the encoder's beta_star update logic and decoder's last_beta_star tracking.
    const uncompressed_values = &[_]f64{ 1.0, 2.5, 3.123, 4.0001, 5.5, 6.78, 7.99999 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf_plus roundtrips pow10 boundary values" {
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

test "elf_plus roundtrips integer values" {
    // Integer-valued floats route to no-erase via the delta == 0 check (no erasable low bits).
    // Verifies the no-erase guards in `eraser` don't break integer round-trips.
    const uncompressed_values = &[_]f64{ 0.0, 1.0, 10.0, 100.0, 1000.0, 1e10 };

    try tester.expectLosslessRoundTrip(
        testing.allocator,
        compress,
        decompress,
        uncompressed_values,
    );
}

test "elf_plus compresses repeated values below raw size" {
    // An integer is never erased, so each repeat is the "10" marker plus XOR case 01: 4 bits.
    const allocator = testing.allocator;

    var uncompressed_values: [500]f64 = undefined;
    @memset(&uncompressed_values, 42.0);

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    try compress(allocator, &uncompressed_values, &compressed_values, "{}");

    try testing.expect(compressed_values.items.len < uncompressed_values.len * @sizeOf(f64));
}

test "elf_plus compresses decimal data below raw size" {
    // Sensor-style values with consistent 2-decimal precision exercise the eraser
    // sweet spot - the erased mantissa noise shrinks XOR outputs and beta_star reuse
    // keeps the per-value overhead at ~1 bit.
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

test "elf_plus rejects corrupted compressed data" {
    const allocator = testing.allocator;
    // A mix of beta_star reuse, no-erase, and fresh-beta_star values so the stream covers all
    // three `eraser` marker cases plus the four `xorCompress` cases.
    const uncompressed_values = &[_]f64{ 1.23, 4.56, 100.01, 42.0, -3.5, 7.89, 1e10 };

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

test "check elf_plus configuration parsing" {
    // Elf+ takes no parameters: an empty configuration must parse, and a configuration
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

test "elf_plus roundtrips values whose digits fill the full f64 precision" {
    // -5.120544077402301e-7 needs 16 significant digits. Starting the digit search at a high
    // exponent made `value * 10^k` integer-valued by rounding alone, so the digit count came out
    // too small and the low digits were erased. The value is checked alone, after a normal value,
    // and between huge values, as the generated distributions produce.
    const value: f64 = -0.0000005120544077402301;
    const cases = [_][]const f64{
        &[_]f64{ 1.0, value },
        &[_]f64{ 1.5, value, 2.25 },
        &[_]f64{ -1.96719011158758e+300, value, -2.81054124741852e+300 },
    };
    for (cases) |uncompressed_values| {
        try tester.expectLosslessRoundTrip(
            testing.allocator,
            compress,
            decompress,
            uncompressed_values,
        );
    }
}

test "elf_plus rejects restoration exponents outside the encoder's range" {
    const allocator = testing.allocator;

    // A tiny value_prime with beta_star = 15 gives alpha = 338, and with beta_star = 0 gives the
    // power 10^-323. Neither can come from `compress`, on the new or the reused beta_star path.
    for ([_]u4{ 0, 15 }) |beta_star| {
        for ([_]bool{ false, true }) |is_reused| {
            var compressed_values = ArrayList(u8).empty;
            defer compressed_values.deinit(allocator);
            try shared_functions.appendValue(allocator, f64, 1.5, &compressed_values);

            var xor_state = shared_structs.XorState{
                .stored_value_prime = @bitCast(@as(f64, 1.5)),
                .stored_leading_zeros = null,
                .stored_trailing_zeros = null,
            };
            var bit_writer = try shared_structs.BulkBitWriter.init(allocator, &compressed_values);
            const tiny_bits: u64 = @bitCast(math.floatTrueMin(f64));

            if (is_reused) {
                // A valid record sets beta_star, then a no-erase record makes value_prime tiny.
                const valid_beta_star: u4 = if (beta_star == 0) 0 else 2;
                const valid_bits: u64 = @bitCast(@as(f64, if (beta_star == 0) 0.0099 else 1.5));
                try bit_writer.writeBits(@as(u2, 0b11), 2);
                try bit_writer.writeBits(valid_beta_star, 4);
                try shared_functions.xorCompress(&bit_writer, valid_bits, &xor_state);
                try bit_writer.writeBits(@as(u2, 0b10), 2);
                try shared_functions.xorCompress(&bit_writer, tiny_bits, &xor_state);
                try bit_writer.writeBits(@as(u1, 0), 1);
            } else {
                try bit_writer.writeBits(@as(u2, 0b11), 2);
                try bit_writer.writeBits(beta_star, 4);
            }
            try shared_functions.xorCompress(&bit_writer, tiny_bits, &xor_state);
            try shared_functions.writeElfEndMarker(&bit_writer, 0b10, 2);
            try bit_writer.flushBits();

            var decompressed_values = ArrayList(f64).empty;
            defer decompressed_values.deinit(allocator);
            try testing.expectError(
                Error.CorruptedCompressedData,
                decompress(allocator, compressed_values.items, &decompressed_values),
            );
        }
    }
}
