// Copyright 2025 TerseTS Contributors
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

//! Contains all shared functions used across TerseTS.

const std = @import("std");
const Allocator = std.mem.Allocator;
const math = std.math;
const ArrayList = std.ArrayList;
const Reader = std.Io.Reader;
const Writer = std.Io.Writer;
const tersets = @import("../tersets.zig");
const tester = @import("../tester.zig");
const Error = tersets.Error;
const testing = std.testing;

const shared_structs = @import("shared_structs.zig");

/// Computes the Root-Mean-Squared-Errors (RMSE) for a segment of the `uncompressed_values`.
/// This function calculates the error between the actual values and the predicted values
/// based on a linear regression model fitted to the segment defined by `seg_start` and `seg_end`.
pub fn computeRMSE(uncompressed_values: []const f64, seg_start: usize, seg_end: usize) Error!f64 {
    const seg_len: f64 = @floatFromInt(seg_end - seg_start + 1);
    if (seg_len <= 1) return 0.0; // If the segment has one or no points, return zero error.

    // Check if the elements of the segment are within the valid range.
    if (uncompressed_values[seg_start] > tester.max_test_value or
        !math.isFinite(uncompressed_values[seg_start]) or
        uncompressed_values[seg_end] > tester.max_test_value or
        !math.isFinite(uncompressed_values[seg_end]))
    {
        return Error.UnsupportedInput;
    }
    // Calculate the slope and intercept of the line connecting the start and end points.
    const rise = uncompressed_values[seg_end] - uncompressed_values[seg_start];
    const slope: f64 = rise / (seg_len - 1);
    const intercept = uncompressed_values[seg_start];
    var sse: f64 = 0;
    var i: usize = seg_start;
    while (i <= seg_end) : (i += 1) {
        if (uncompressed_values[i] > tester.max_test_value or
            !math.isFinite(uncompressed_values[i])) return Error.UnsupportedInput;

        const scaled_time = @as(f64, @floatFromInt(i - seg_start)); // small numbers: 0,1,2,...
        const pred = intercept + slope * scaled_time;
        const diff = uncompressed_values[i] - pred;
        sse += diff * diff;
    }
    return math.sqrt(sse / seg_len);
}

/// Append `value` of `type` determined at compile time to `compressed_values`.
pub fn appendValue(
    allocator: Allocator,
    comptime T: type,
    value: T,
    compressed_values: *ArrayList(u8),
) !void {
    // Compile-time type check
    switch (@TypeOf(value)) {
        u64, i64, f64, usize => {
            const value_as_bytes: [8]u8 = @bitCast(value);
            try compressed_values.appendSlice(allocator, value_as_bytes[0..]);
        },
        u32, i32, f32 => {
            const value_as_bytes: [4]u8 = @bitCast(value);
            try compressed_values.appendSlice(allocator, value_as_bytes[0..]);
        },
        u8, i8 => {
            const value_as_bytes: u8 = @bitCast(value);
            try compressed_values.append(allocator, value_as_bytes);
        },
        else => @compileError("Unsupported type for append value function"),
    }
}

/// Append `compressed_value` and `index` to `compressed_values`.
pub fn appendValueAndIndexToArrayList(
    allocator: Allocator,
    compressed_value: f64,
    index: usize,
    compressed_values: *ArrayList(u8),
) !void {
    const valueAsBytes: [8]u8 = @bitCast(compressed_value);
    try compressed_values.appendSlice(allocator, valueAsBytes[0..]);
    const indexAsBytes: [8]u8 = @bitCast(index); // No -1 due to 0 indexing.
    try compressed_values.appendSlice(allocator, indexAsBytes[0..]);
}

/// Read a value of type `T` from `values` starting at `*offset`, advancing `*offset` by
/// `@sizeOf(T)`.
pub fn readOffsetValue(comptime T: type, values: []const u8, offset: *usize) Error!T {
    const offset_delta = @sizeOf(T);
    // Guard `offset.* > values.len` first so the subtraction below cannot wrap on unsafe builds.
    if (offset.* > values.len or values.len - offset.* < offset_delta) return Error.UnsupportedInput;

    // Read into a fixed-size byte array, then bit-cast.
    var bytes: [@sizeOf(T)]u8 = undefined;
    std.mem.copyForwards(u8, bytes[0..], values[offset.* .. offset.* + offset_delta]);

    offset.* += offset_delta;
    const value: T = @bitCast(bytes);
    return value;
}

/// Test if the RMSE of the linear regression line that fits the points in the segment in `values`
/// is within the `error_bound`.
pub fn testRMSEisWithinErrorBound(
    values: []const f64,
    error_bound: f32,
) !void {
    // At least two points are needed to form a line.
    if (values.len < 2) return;

    const rmse = try computeRMSE(values, 0, values.len - 1);
    try testing.expect(rmse <= error_bound);
}

/// Computes the maximum absolute (Chebyshev, L-inf) error between the actual values and the
/// linear interpolation over a segment of the input array. This function fits a straight
/// line between the values at `seg_start` and `seg_end` in `uncompressed_values`, then
/// calculates the maximum absolute difference between the actual values and the predicted
/// values (from the fitted line) for all indices in the segment `[seg_start, seg_end]`.
pub fn computeMaxAbsoluteError(
    uncompressed_values: []const f64,
    seg_start: usize,
    seg_end: usize,
) f64 {
    const seg_len: f64 = @floatFromInt(seg_end - seg_start + 1);
    if (seg_len <= 2) return 0.0; // If the segment has less than 3 points, return zero error.

    const rise = uncompressed_values[seg_end] - uncompressed_values[seg_start];
    const slope: f64 = rise / (seg_len - 1);
    const intercept: f64 = uncompressed_values[seg_start] - slope * @as(
        f64,
        @floatFromInt(seg_start),
    );

    // Calculate the maximum absolute error of the segment.
    var linf: f64 = 0;
    var i = seg_start;
    while (i <= seg_end) : (i += 1) {
        const pred = slope * @as(f64, @floatFromInt(i)) + intercept; // Predicted value.
        // Difference between actual and predicted.
        const diff = @abs(uncompressed_values[i] - pred);
        linf = @max(diff, linf);
    }

    // Return max abs.
    return linf;
}

/// Auxiliary function to validate of the decompressed time series is within the error bound of the
/// uncompressed time series. The function returns true if all elements are within the error bound,
/// false otherwise.
pub fn isWithinErrorBound(
    uncompressed_values: []const f64,
    decompressed_values: []const f64,
    error_bound: f32,
) bool {
    if (uncompressed_values.len != decompressed_values.len) {
        return false;
    }

    for (0..uncompressed_values.len) |index| {
        const uncompressed_value = uncompressed_values[index];
        const decompressed_value = decompressed_values[index];
        if (@abs(uncompressed_value - decompressed_value) > error_bound) return false;
    }
    return true;
}

/// Reads a value of compile-time known type `T` from the beginning of the `compressed_values` byte
/// slice. Returns the value if the `compressed_values` contains at least `@sizeOf(T)` bytes. Return
/// an error otherwise.
pub fn readValue(comptime T: type, compressed_values: []const u8) Error!T {
    const size = @sizeOf(T);
    if (size > compressed_values.len) {
        return Error.UnsupportedInput; // Not enough bytes to read the value.
    }
    return @bitCast(compressed_values[0..size].*);
}

/// Returns `true` if two floating-point `value_a` and `value_b` numbers are approximately equal,
/// using both absolute and relative tolerances to account for rounding errors. This function is
/// necessary because direct comparison of floating-point values can fail due to rounding errors
/// and representation limitations inherent in floating-point arithmetic. Absolute tolerance is used
/// for values close to zero, while relative tolerance is used for larger magnitude values to ensure
/// a meaningful comparison. The values are fixed to 1e-12 and 1e-15 for absolute and relative
/// tolerances, respectively, which are suitable for f64 values.
pub fn isApproximatelyEqual(value_a: f64, value_b: f64) bool {
    if (value_a == value_b) return true;
    if (!math.isFinite(value_a) or !math.isFinite(value_b))
        return value_a == value_b; // Handle NaN and infinities.
    const abs_diff = @abs(value_a - value_b);
    const max_abs = @max(@abs(value_a), @abs(value_b));
    return abs_diff <= shared_structs.ABS_EPS or abs_diff <= max_abs * shared_structs.REL_EPS;
}

/// Encodes a signed i64 `value` into an unsigned 64-bit integer (u64) using ZigZag encoding.
/// ZigZag encoding maps small signed integers (both positive and negative) to small
/// unsigned integers, which is useful for variable-length encoding schemes.
pub fn encodeZigZag(value: i64) u64 {
    return @bitCast((value << 1) ^ (value >> 63));
}

/// Decodes an u64 `value` back into a signed 64-bit integer (i64) using ZigZag decoding.
/// This reverses the transformation performed by `zigzagEncode`.
pub fn decodeZigZag(value: u64) i64 {
    // Revert logical shift.
    const shifted_value = value >> 1;
    const last_bit: u64 = value & 1;

    // Make a signed value 0 or -1.
    // last_bit == 0 -> sign = 0.
    // last_bit == 1 -> sign = -1.
    const sign: i64 = -@as(i64, @intCast(last_bit));

    // Reinterpret sign as an unsigned mask: 0 or 0xFFFF...FFFF.
    const sign_mask: u64 = @bitCast(sign);

    return @bitCast(shifted_value ^ sign_mask);
}

/// Encodes an array of u64 `values` using Elias Gamma encoding. Elias Gamma encoding is a
/// universal code that represents integers using a prefix of zero bits followed by the binary
/// representation of the integer. This encoding is efficient for small positive integers and is
/// commonly used in data compression. The memory `allocator` is used to allocate the resulting
/// encoded data. The function returns an `ArrayList(u8)` containing the encoded data, or an error
/// if the input is unsupported or if memory allocation fails.
pub fn encodeEliasGamma(
    allocator: Allocator,
    values: []const u64,
    encoded_values: *ArrayList(u8),
) !void {
    var bit_writer = try shared_structs.BitWriter.init(allocator, encoded_values);

    for (values) |value| {
        if (value == 0) {
            // Elias Gamma encoding is not defined for zero.
            return Error.UnsupportedInput;
        }
        // Calculate n = floor(log2(value)).
        const nbits: u16 = math.log2_int(u64, value);

        // Write `nbits` zero bits followed by the value itself.
        for (0..nbits) |_| {
            try bit_writer.writeBits(@as(u1, 0b0), 1);
        }
        try bit_writer.writeBits(value, nbits + 1);
    }
    try bit_writer.flushBits();
}

/// Decodes an array of u8 `compressed_values` previously encoded using Elias Gamma encoding.
/// The memory `allocator` is used to allocate the resulting decoded data. The function returns
/// an `ArrayList(u64)` containing the decoded data, or an error if the input is unsupported,
/// meaning it was not encoded using Elias Gamma encoder or corrupted. Any other memory related
/// error is also returned.
pub fn decodeEliasGamma(
    allocator: Allocator,
    compressed_values: []const u8,
    decoded_values: *ArrayList(u64),
) !void {
    // Create bit reader over full byte slice.
    const reader = Reader.fixed(compressed_values);
    var bit_reader = shared_structs.BitReader.init(reader);

    while (true) {
        // Count leading zeros.
        var leading_bits_number: u16 = 0;
        while (true) {
            const leading_bit: u8 = bit_reader.readBitsNoEof(u8, 1) catch |err| {
                if (err == error.EndOfStream) {
                    // No more values to decode.
                    return;
                }
                // Some other error occurred.
                return Error.ByteStreamError;
            };

            if (leading_bit == 1) break;
            leading_bits_number += 1;
        }

        // Read the value bits.
        if (leading_bits_number == 0) {
            try decoded_values.append(allocator, 1);
        } else {
            const suffix: u64 = bit_reader.readBitsNoEof(u64, leading_bits_number) catch |err| {
                // If we cannot read all k bits, the stream is malformed.
                if (err == error.EndOfStream) {
                    return Error.ByteStreamError;
                }
                return Error.ByteStreamError;
            };
            // Combine leading 1 bit with suffix to form the decoded value.
            const value: u64 = (@as(u64, 1) << @intCast(leading_bits_number)) | suffix;
            try decoded_values.append(allocator, value);
        }
    }
}

/// Convert a floating f64 `value` to its u64 representation, ensuring the sign bit is preserved
/// in the most significant bit. This is useful for comparing floating-point values in a way that
/// respects their ordering, including negative values. The function returns the `u64`, where the
/// sign bit is preserved in the most significant bit.
pub fn floatBitsOrdered(value: f64) u64 {
    const value_bits: u64 = @bitCast(value);
    // If negative: flip all bits (mirror to top range).
    return if ((value_bits >> 63) == 1)
        ~value_bits
    else
        value_bits | (@as(u64, 1) << 63);
}

/// Convert a u64 `value` back to its original `f64` representation, ensuring the sign bit is
/// restored correctly. This is useful for decompressing values that were quantized and
/// bit-packed, preserving the original ordering of the floating-point values.
pub fn orderedBitsToFloat(value: u64) f64 {
    return if ((value >> 63) == 1)
        @bitCast(value & ~(@as(u64, 1) << 63))
    else
        @bitCast(~value);
}

/// Creates a uniform quantization bucket based on the provided `error_bound`. In theory, the bucket
/// size is `2 * error_bound`, since uniform quantization guarantees a maximum reconstruction error
/// of `bucket_size / 2`. However, in practice, floating-point rounding and cancellation can cause
/// the actual error to slightly exceed the theoretical bound. To improve numerical stability, the
/// function shrink the bucket slightly and use `1.998 * error_bound` instead of `2 * error_bound`.
/// This ~0.1% safety margin helps ensure that the maximum decompression error still satisfies the
/// user-provided `error_bound`.
pub fn createQuantizationBucket(error_bound: f32) f64 {
    return @floatCast(1.998 * error_bound);
}

/// Helper function to ensure that the `index` is within range of the `len`.
/// If not, returns `Error.CorruptedCompressedData`.
pub fn ensureIndexWithinLength(index: u64, len: u64) Error!void {
    if (index >= len) return Error.CorruptedCompressedData;
}

/// Helper function to ensure that the `offset` stays in-bounds of the `total_bytes_available`
/// when the `required_bytes` are read. If not, returns `Error.CorruptedCompressedData`.
pub fn ensureEnoughBytesAreAvailable(
    total_bytes_available: []const u8,
    offset: u64,
    required_bytes: u64,
) Error!void {
    if (offset + required_bytes > total_bytes_available.len)
        return Error.CorruptedCompressedData;
}

/// Write a u64 `value` with `bit_writer` to a bit stream using a compact bit-packed encoding
/// scheme. The encoding uses 2 header bits to indicate how many bits are required to represent
/// `value`: 00 is 8 bits, 01 is 16 bits, 10 is 32 bits, and 11 is 64 bits. This encoding reduces
/// the total number of bits when most values are small. The `WriterType` is the type of the
/// underlying writer used by `bit_writer`. `bit_writer` is a pointer to the initialized `BitWriter`
/// that receives the encoded bits. The function returns an error if any occurrs.
pub fn bitpackU64(
    comptime WriterType: type,
    value: u64,
    bit_writer: *shared_structs.BitWriter(.little, WriterType),
) !void {
    if (value <= 0xFF) { // 8-bits.
        // Header: 00.
        try bit_writer.writeBits(@as(u1, 0b0), 1);
        try bit_writer.writeBits(@as(u1, 0b0), 1);
        try bit_writer.writeBits(@as(u8, @intCast(value)), 8);
    } else if (value <= 0xFFFF) { // 16-bits.
        // Header: 01.
        try bit_writer.writeBits(@as(u1, 0b0), 1);
        try bit_writer.writeBits(@as(u1, 0b1), 1);
        try bit_writer.writeBits(@as(u16, @intCast(value)), 16);
    } else if (value <= 0xFFFFFFFF) { // 32-bits.
        // Header: 10.
        try bit_writer.writeBits(@as(u1, 0b1), 1);
        try bit_writer.writeBits(@as(u1, 0b0), 1);
        try bit_writer.writeBits(@as(u32, @intCast(value)), 32);
    } else { // 64-bits (no compression).
        // Header: 11.
        try bit_writer.writeBits(@as(u1, 0b1), 1);
        try bit_writer.writeBits(@as(u1, 0b1), 1);
        try bit_writer.writeBits(@as(u64, value), 64);
    }
}

/// Returns the number of bits needed to represent the given unsigned `value`. If `value` is 0, the
/// function returns 0. This function uses the count leading zeros (clz) intrinsic to efficiently
/// calculate the bit width.
pub fn bitsNeededUnsigned(value: u64) u8 {
    if (value == 0) return 0;
    return @intCast(64 - @clz(value));
}

/// Return the absolute area of the triangle defined by three points. The points are represented as
/// `DiscretePoint` structs, which contain an `index` and a `value`. The `index` represents the
/// position of the point in the original uncompressed series, while the `value` represents the
/// value of the point. The function calculates the area using the formula for the area of a
/// triangle given by three points in a 2D plane, where the x-coordinate is given by the `index` and
/// the y-coordinate is given by the `value`. The function returns the absolute value of the area.
pub fn calculateTriangleArea(
    left_point: shared_structs.DiscretePoint,
    central_point: shared_structs.DiscretePoint,
    right_point: shared_structs.DiscretePoint,
) f64 {
    const x1: f64 = @floatFromInt(left_point.index);
    const y1: f64 = left_point.value;
    const x2: f64 = @floatFromInt(central_point.index);
    const y2: f64 = central_point.value;
    const x3: f64 = @floatFromInt(right_point.index);
    const y3: f64 = right_point.value;

    return @abs((x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)) / 2.0);
}

/// Return the index of the largest `shared_structs.leading_zero_buckets` entry that does not
/// exceed `leading_zeros`. Chimp-family streams store this index in
/// `shared_structs.leading_zero_bucket_bits` bits.
pub fn leadingZeroBucketIndex(leading_zeros: u6) u3 {
    return shared_structs.leading_zero_bucket_index[leading_zeros];
}

/// Write the Chimp-family end-of-stream marker with `bit_writer`: a "stored meaningful bits"
/// marker whose meaningful-bit count is 0, preceded by `ring_slot_bits` zero bits for the ring
/// slot (0 for Chimp64). Real values always store at least one meaningful bit, so a count of 0
/// unambiguously ends the stream and the decoder needs no explicit value count.
pub fn writeChimpEndMarker(
    bit_writer: *shared_structs.BulkBitWriter,
    ring_slot_bits: u16,
) Error!void {
    try bit_writer.writeBits(@as(u2, 0b01), 2);
    if (ring_slot_bits > 0) try bit_writer.writeBits(@as(u7, 0), ring_slot_bits);
    try bit_writer.writeBits(@as(u3, 0), shared_structs.leading_zero_bucket_bits);
    try bit_writer.writeBits(@as(u6, 0), 6);
}

/// Return the significand position of `value_abs`, plus `is_negative_power_of_ten` for the
/// 10^-i corner case where erasing would not preserve that position (paper Theorem 3).
pub fn significandPosition(value_abs: f64) struct {
    position: i16,
    is_negative_power_of_ten: bool,
} {
    if (value_abs >= 1.0) {
        // Find i such that 10^i <= value_abs < 10^(i+1), so significand position = i >= 0.
        for (0..shared_structs.power_of_10_table.len - 1) |i| {
            if (value_abs < shared_structs.power_of_10_table[i + 1]) {
                return .{ .position = @intCast(i), .is_negative_power_of_ten = false };
            }
        }
    } else {
        // Find i such that 10^-i <= value_abs < 10^-(i-1), so significand position = -i.
        // is_negative_power_of_ten fires when value_abs lands exactly on the lower boundary.
        for (1..shared_structs.negative_power_of_10_table.len) |i| {
            if (value_abs >= shared_structs.negative_power_of_10_table[i]) {
                return .{
                    .position = -@as(i16, @intCast(i)),
                    .is_negative_power_of_ten = value_abs ==
                        shared_structs.negative_power_of_10_table[i],
                };
            }
        }
    }
    // Fallback for values outside the tables (|value| >= 10^20 or |value| < 10^-20).
    // is_negative_power_of_ten must stay true only for exact negative powers (value = 10^-i, i >
    // 0), so guard on log10v < 0: a large positive power like 1e12 also has integral log10 but is
    // NOT the 10^-i corner case and must not be flagged (that would wrongly force beta_star = 0).
    const log10v = @log10(value_abs);
    return .{
        .position = @intFromFloat(@floor(log10v)),
        .is_negative_power_of_ten = (log10v < 0 and log10v == @floor(log10v)),
    };
}

/// Return f(alpha) for `alpha`, reading `f_alpha_table` when it is in range.
pub fn getFAlpha(alpha: i32) i32 {
    if (alpha >= shared_structs.f_alpha_table.len) {
        // Rare: alpha > 20 happens for very small values (|value| < 1e-10). When this hits,
        // the `eraser`'s downstream `eraseBits > 4` check usually routes to no-erase.
        return @intFromFloat(@ceil(@as(f64, @floatFromInt(alpha)) * @log2(@as(f64, 10.0))));
    }
    return @as(i32, shared_structs.f_alpha_table[@intCast(alpha)]);
}

/// Return 10^`i`, reading `power_of_10_table` when `i` is in range.
pub fn getPositivePowerOfTen(i: i32) f64 {
    if (i >= shared_structs.power_of_10_table.len) {
        return math.pow(f64, 10.0, @floatFromInt(i));
    }
    return shared_structs.power_of_10_table[@intCast(i)];
}

/// Return 10^-`i`, reading `negative_power_of_10_table` when `i` is in range.
pub fn getNegativePowerOfTen(i: i32) f64 {
    if (i >= shared_structs.negative_power_of_10_table.len) {
        return math.pow(f64, 10.0, -@as(f64, @floatFromInt(i)));
    }
    return shared_structs.negative_power_of_10_table[@intCast(i)];
}

/// Return `value` rounded away from zero to `alpha` decimal places.
pub fn roundUp(value: f64, alpha: i32) f64 {
    const scale = getPositivePowerOfTen(alpha);
    if (value < 0) return @floor(value * scale) / scale;
    return @ceil(value * scale) / scale;
}

/// Return the original value for an erased `value_prime` and its `beta_star`, inverting the Elf
/// family's eraser. Returns `Error.CorruptedCompressedData` when the pair cannot come from a valid
/// stream.
pub fn restorer(value_prime: f64, beta_star: u8) Error!f64 {
    // A corrupted stream can reconstruct 0, an infinity or NaN here, which would trap the
    // `@intFromFloat` in `significandPosition`.
    if (!math.isFinite(value_prime) or value_prime == 0.0) return Error.CorruptedCompressedData;

    const significand_position = significandPosition(@abs(value_prime)).position;
    if (beta_star == 0) {
        // The value was 10^-negative_exponent, one significand position above value_prime
        // (Theorem 3). The encoders only erase exponents in [0, 20].
        const negative_exponent: i32 = -@as(i32, significand_position) - 1;
        if (negative_exponent < 0 or
            negative_exponent >= shared_structs.negative_power_of_10_table.len)
        {
            return Error.CorruptedCompressedData;
        }
        const restored_value = getNegativePowerOfTen(negative_exponent);
        return if (value_prime < 0) -restored_value else restored_value;
    }
    // The encoders erase only when alpha is in [0, 20]. A larger alpha overflows `roundUp` to NaN.
    const alpha: i32 = @as(i32, beta_star) - @as(i32, significand_position) - 1;
    if (alpha < 0 or alpha >= shared_structs.f_alpha_table.len)
        return Error.CorruptedCompressedData;
    return roundUp(value_prime, alpha);
}

/// Write `value_prime_bits` to `bit_writer` as one of four XOR cases, updating `state` in place.
/// Implements the paper's XOR_cmp.
pub fn xorCompress(
    bit_writer: *shared_structs.BulkBitWriter,
    value_prime_bits: u64,
    state: *shared_structs.XorState,
) Error!void {
    const xor_value = state.stored_value_prime ^ value_prime_bits;

    // Case 01: identical value.
    if (xor_value == 0) {
        try bit_writer.writeBits(@as(u2, 0b01), 2);
        return;
    }

    const exact_leading_zeros: u6 = @intCast(@clz(xor_value));
    const exact_trailing_zeros: u6 = @intCast(@ctz(xor_value));
    const leading_bucket_index = leadingZeroBucketIndex(exact_leading_zeros);
    const new_leading_zeros = shared_structs.leading_zero_buckets[leading_bucket_index];

    // Case 00: reuse the stored window, possible when the meaningful bits fit inside it.
    if (state.stored_leading_zeros) |bucket_leading_zeros| {
        if (state.stored_trailing_zeros) |bucket_trailing_zeros| {
            if (new_leading_zeros == bucket_leading_zeros and
                exact_trailing_zeros >= bucket_trailing_zeros)
            {
                const center_bits: u16 = shared_structs.bits_per_value -
                    @as(u16, bucket_leading_zeros) - @as(u16, bucket_trailing_zeros);
                const meaningful: u64 = xor_value >> bucket_trailing_zeros;
                try bit_writer.writeBits(@as(u2, 0b00), 2);
                try bit_writer.writeBits(meaningful, center_bits);
                state.stored_value_prime = value_prime_bits;
                return;
            }
        }
    }

    // Cases 10/11: write a new bucket. The top meaningful bit is always 1, so only
    // `center_bits - 1` bits are stored and the decoder prepends it.
    const center_bits: u16 = shared_structs.bits_per_value - @as(u16, new_leading_zeros) - @as(
        u16,
        exact_trailing_zeros,
    );
    const meaningful_bit_count: u16 = center_bits - 1;
    // Two-step shift avoids `xor_value >> 64` UB when exact_trailing_zeros = 63 (center_bits = 1).
    const meaningful: u64 = (xor_value >> exact_trailing_zeros) >> 1;

    if (center_bits <= 16) {
        // Case 10 (2 + 3 + 4 + (center-1) bits): center count fits in 4 bits.
        // The mask & 0xf wraps `center_bits = 16` to 0; the decoder remaps 0 -> 16.
        try bit_writer.writeBits(@as(u2, 0b10), 2);
        try bit_writer.writeBits(leading_bucket_index, shared_structs.leading_zero_bucket_bits);
        try bit_writer.writeBits(@as(u4, @intCast(center_bits & 0xf)), 4);
        try bit_writer.writeBits(meaningful, meaningful_bit_count);
    } else {
        // Case 11 (2 + 3 + 6 + (center-1) bits): center count fits in 6 bits.
        // The mask & 0x3f wraps `center_bits = 64` to 0; the decoder remaps 0 -> 64.
        try bit_writer.writeBits(@as(u2, 0b11), 2);
        try bit_writer.writeBits(leading_bucket_index, shared_structs.leading_zero_bucket_bits);
        try bit_writer.writeBits(@as(u6, @intCast(center_bits & 0x3f)), 6);
        try bit_writer.writeBits(meaningful, meaningful_bit_count);
    }

    state.stored_leading_zeros = new_leading_zeros;
    state.stored_trailing_zeros = exact_trailing_zeros;
    state.stored_value_prime = value_prime_bits;
}

/// Write the Elf family's end-of-stream marker with `bit_writer`: the codec's no-erase prefix,
/// `no_erase_marker` in `marker_bits` bits, then a case-11 XOR header that no value produces.
pub fn writeElfEndMarker(
    bit_writer: *shared_structs.BulkBitWriter,
    no_erase_marker: u2,
    marker_bits: u16,
) Error!void {
    try bit_writer.writeBits(no_erase_marker, marker_bits);
    try bit_writer.writeBits(@as(u2, 0b11), 2);
    try bit_writer.writeBits(
        shared_structs.elf_end_marker_lead_index,
        shared_structs.leading_zero_bucket_bits,
    );
    try bit_writer.writeBits(shared_structs.elf_end_marker_center_raw, 6);
}

/// Read one XOR case from `bit_reader` and return the reconstructed value_prime bits, updating
/// `state` in place. Returns null at the end-of-stream marker. Mirror of `xorCompress`.
pub fn xorDecompress(
    bit_reader: *shared_structs.BulkBitReader,
    state: *shared_structs.XorState,
) Error!?u64 {
    const flag = bit_reader.readBitsNoEof(u2, 2) catch return Error.CorruptedCompressedData;

    switch (flag) {
        // Case 01: repeated value. value_prime = stored_value_prime, no state change.
        0b01 => return state.stored_value_prime,

        // Case 00: bucket reuse. Read center_bits of XOR using the stored window.
        0b00 => {
            const bucket_leading_zeros =
                state.stored_leading_zeros orelse return Error.CorruptedCompressedData;
            const bucket_trailing_zeros =
                state.stored_trailing_zeros orelse return Error.CorruptedCompressedData;
            const center_bits: u16 =
                shared_structs.bits_per_value - @as(u16, bucket_leading_zeros) - @as(
                    u16,
                    bucket_trailing_zeros,
                );
            const meaningful =
                bit_reader.readBitsNoEof(u64, center_bits) catch
                    return Error.CorruptedCompressedData;
            // The encoder routes xor == 0 through case 01, never case 00, so meaningful is
            // always non-zero here. Reject a corrupted stream that encodes a zero-XOR reuse
            // instead of silently repeating the previous value.
            if (meaningful == 0) return Error.CorruptedCompressedData;
            const xor_value = meaningful << bucket_trailing_zeros;
            const value_prime_bits = state.stored_value_prime ^ xor_value;
            state.stored_value_prime = value_prime_bits;
            return value_prime_bits;
        },

        // Case 10: new bucket, center_bits <= 16.
        0b10 => {
            const leading_bucket_index =
                bit_reader.readBitsNoEof(u3, shared_structs.leading_zero_bucket_bits) catch
                    return Error.CorruptedCompressedData;
            const center_raw =
                bit_reader.readBitsNoEof(u4, 4) catch return Error.CorruptedCompressedData;
            const new_leading_zeros = shared_structs.leading_zero_buckets[leading_bucket_index];
            // Encoder wrote `center_bits & 0xf`; the 0 sentinel decodes back to 16.
            const center_bits: u16 = if (center_raw == 0) 16 else @as(u16, center_raw);
            // No geometry check is needed, unlike case 11: any bucket is at most 24 and
            // `center_bits` at most 16 here, so the subtraction below cannot underflow.
            const new_trailing_zeros: u6 =
                @intCast(shared_structs.bits_per_value - @as(u16, new_leading_zeros) - center_bits);
            // Read center-1 meaningful bits; prepend the implicit top 1 and shift into place.
            const meaningful =
                bit_reader.readBitsNoEof(u64, center_bits - 1) catch
                    return Error.CorruptedCompressedData;
            const xor_value = ((meaningful << 1) | 1) << new_trailing_zeros;
            const value_prime_bits = state.stored_value_prime ^ xor_value;
            state.stored_value_prime = value_prime_bits;
            state.stored_leading_zeros = new_leading_zeros;
            state.stored_trailing_zeros = new_trailing_zeros;
            return value_prime_bits;
        },

        // Case 11: new bucket, center_bits > 16.
        0b11 => {
            const leading_bucket_index = bit_reader.readBitsNoEof(
                u3,
                shared_structs.leading_zero_bucket_bits,
            ) catch return Error.CorruptedCompressedData;
            const center_raw = bit_reader.readBitsNoEof(u6, 6) catch
                return Error.CorruptedCompressedData;
            // The end-of-stream marker; see `shared_structs.elf_end_marker_lead_index`.
            if (leading_bucket_index == shared_structs.elf_end_marker_lead_index and
                center_raw == shared_structs.elf_end_marker_center_raw) return null;
            const new_leading_zeros = shared_structs.leading_zero_buckets[leading_bucket_index];
            // Encoder wrote `center_bits & 0x3f`; the 0 sentinel decodes back to 64.
            const center_bits: u16 = if (center_raw == 0) 64 else @as(u16, center_raw);
            // Reject a bucket and center that do not fit in 64 bits before the cast below.
            if (@as(u16, new_leading_zeros) + center_bits > shared_structs.bits_per_value)
                return Error.CorruptedCompressedData;
            const new_trailing_zeros: u6 = @intCast(
                shared_structs.bits_per_value - @as(u16, new_leading_zeros) - center_bits,
            );
            const meaningful = bit_reader.readBitsNoEof(u64, center_bits - 1) catch
                return Error.CorruptedCompressedData;
            const xor_value = ((meaningful << 1) | 1) << new_trailing_zeros;
            const value_prime_bits = state.stored_value_prime ^ xor_value;
            state.stored_value_prime = value_prime_bits;
            state.stored_leading_zeros = new_leading_zeros;
            state.stored_trailing_zeros = new_trailing_zeros;
            return value_prime_bits;
        },
    }
}

/// Merge the elements in `segments_metadata` using Alg. 2 and store the
/// results in `merged_segments_metadata`. The segments are merged based on the intercept value.
/// The `allocator` is used to allocate memory for the intermediate representations needed.
pub fn mergeSegmentsMetadata(
    allocator: Allocator,
    segments_metadata: ArrayList(shared_structs.SegmentMetadata),
    merged_segments_metadata: *ArrayList(shared_structs.SegmentMetadata),
) !void {
    var indices_array = ArrayList(usize).empty;
    defer indices_array.deinit(allocator);

    const SegmentList = ArrayList(shared_structs.SegmentMetadata);
    var segments_metadata_map = shared_structs.HashMapf64(SegmentList).init(allocator);
    defer {
        // Deinit all ArrayList instances within the HashMap before deinit it.
        var iterator = segments_metadata_map.iterator();
        while (iterator.next()) |entry| {
            entry.value_ptr.*.deinit(allocator);
        }
        segments_metadata_map.deinit();
    }

    // Iteratively populate `segments_metadata_map` based on the quantized intercept values to
    // find the common intercept between the segments. Segments with the same intercept
    // can be merged if the upper and lower bounds of one segment are contained within the lower
    // and upper bounds of the other segment.
    for (segments_metadata.items) |segment_metadata| {
        try appendSegmentMetadata(
            allocator,
            &segments_metadata_map,
            segment_metadata,
        );
    }

    var iterator = segments_metadata_map.iterator();
    while (iterator.next()) |entry| {
        const metadata_array = entry.value_ptr.*;

        // Sort in asc order based on the lower bound's slope. Alg 2. Line 5. This enables finding
        // the segments contained inside other segments and merge them.
        std.mem.sort(
            shared_structs.SegmentMetadata,
            metadata_array.items,
            {},
            compareMetadataBySlope,
        );

        var merge_metadata: shared_structs.SegmentMetadata = .{
            .start_index = 0.0,
            .intercept = metadata_array.items[0].intercept,
            .lower_bound_slope = metadata_array.items[0].lower_bound_slope,
            .upper_bound_slope = metadata_array.items[0].upper_bound_slope,
        };
        try indices_array.append(allocator, metadata_array.items[0].start_index);

        for (1..metadata_array.items.len) |index| {
            const current_metadata = metadata_array.items[index];

            if ((current_metadata.lower_bound_slope <= merge_metadata.upper_bound_slope) and
                (current_metadata.upper_bound_slope >= merge_metadata.lower_bound_slope))
            {
                // The current segment metadata can be merged. Update the bounds's slopes.
                try indices_array.append(allocator, current_metadata.start_index);
                merge_metadata.lower_bound_slope = @max(
                    merge_metadata.lower_bound_slope,
                    current_metadata.lower_bound_slope,
                );
                merge_metadata.upper_bound_slope = @min(
                    merge_metadata.upper_bound_slope,
                    current_metadata.upper_bound_slope,
                );
            } else {
                // The current segment metadata cannot be merged. Append the merged metadata and
                // create a new one.
                for (indices_array.items) |current_segment_index| {
                    try merged_segments_metadata.append(allocator, .{
                        .start_index = current_segment_index,
                        .intercept = merge_metadata.intercept,
                        .lower_bound_slope = merge_metadata.lower_bound_slope,
                        .upper_bound_slope = merge_metadata.upper_bound_slope,
                    });
                }
                indices_array.clearRetainingCapacity();
                merge_metadata = .{
                    .start_index = 0.0,
                    .intercept = current_metadata.intercept,
                    .lower_bound_slope = current_metadata.lower_bound_slope,
                    .upper_bound_slope = current_metadata.upper_bound_slope,
                };
                try indices_array.append(allocator, current_metadata.start_index);
            }
        }

        // Append the final merged segment metadata.
        for (indices_array.items) |index| {
            try merged_segments_metadata.append(allocator, .{
                .start_index = index,
                .intercept = merge_metadata.intercept,
                .lower_bound_slope = merge_metadata.lower_bound_slope,
                .upper_bound_slope = merge_metadata.upper_bound_slope,
            });
        }
        indices_array.clearRetainingCapacity();
    }

    // This step is needed since the indices order is lost due to the HashMap.
    std.mem.sort(
        shared_structs.SegmentMetadata,
        merged_segments_metadata.items,
        {},
        compareMetadataByStartIndex,
    );
}

/// Return `value` rounded down to a multiple of `error_bound`, or `value` itself if `error_bound`
/// is zero.
pub fn quantizeFloor(value: f64, error_bound: f32) f64 {
    if (error_bound != 0) {
        return @floor(value / error_bound) * error_bound;
    }
    return value;
}

/// Appends the `metadata` to the HashMap `metadata_map`. The `allocator` is used for allocating
/// the memory for a new ArrayList if the `metadata.intercept` does not exist.
pub fn appendSegmentMetadata(
    allocator: Allocator,
    metadata_map: *shared_structs.HashMapf64(
        ArrayList(shared_structs.SegmentMetadata),
    ),
    metadata: shared_structs.SegmentMetadata,
) !void {
    const get_result = try metadata_map.getOrPut(metadata.intercept);
    if (!get_result.found_existing) {
        get_result.value_ptr.* = ArrayList(shared_structs.SegmentMetadata).empty;
    }
    try get_result.value_ptr.*.append(allocator, metadata);
}

/// Compares `metadata_one` and `metadata_two` by their lower bound slope.
pub fn compareMetadataBySlope(
    _: void,
    metadata_one: shared_structs.SegmentMetadata,
    metadata_two: shared_structs.SegmentMetadata,
) bool {
    return metadata_one.lower_bound_slope < metadata_two.lower_bound_slope;
}

/// Compares `metadata_one` and `metadata_two` by their start index.
pub fn compareMetadataByStartIndex(
    _: void,
    metadata_one: shared_structs.SegmentMetadata,
    metadata_two: shared_structs.SegmentMetadata,
) bool {
    return metadata_one.start_index < metadata_two.start_index;
}

test "zigzag can encode and decode small signed integers correctly" {
    const default_random = tester.getDefaultRandomGenerator();
    const number_of_tests = tester.generateNumberOfValues(default_random);
    // Using math.maxInt(i64) would generate only large integers due to the biases.
    // Thus, limit the range to ensure that small integers are generated.
    for (0..number_of_tests) |_| {
        const original = tester.generateBoundRandomInteger(
            i64,
            -1e5,
            1e5,
            default_random,
        );
        const encoded = encodeZigZag(original);
        const decoded = decodeZigZag(encoded);
        try testing.expectEqual(decoded, original);
    }
}

test "zigzag can encode and decode big signed integers correctly" {
    const default_random = tester.getDefaultRandomGenerator();
    const number_of_tests = tester.generateNumberOfValues(default_random);
    // Using math.maxInt(i64) would generate only large integers due to the biases.
    for (0..number_of_tests) |_| {
        const original = tester.generateBoundRandomInteger(
            i64,
            -math.maxInt(i64),
            math.maxInt(i64),
            default_random,
        );
        const encoded = encodeZigZag(original);
        const decoded = decodeZigZag(encoded);
        try testing.expectEqual(decoded, original);
    }

    for (0..number_of_tests) |_| {
        const original = tester.generateBoundRandomInteger(
            i64,
            -1e5,
            1e5,
            default_random,
        );
        const encoded = encodeZigZag(original);
        const decoded = decodeZigZag(encoded);
        try testing.expectEqual(decoded, original);
    }
}

test "encodeEliasGamma can encode simple values correctly" {
    const allocator = std.testing.allocator;

    const vals = [_]u64{ 15, 7, 3, 1 };
    var encoded_values = ArrayList(u8).empty;
    defer encoded_values.deinit(allocator);
    try encodeEliasGamma(allocator, &vals, &encoded_values);

    // The expected encoded values for 15, 7, 3, 1 are:
    // at encoded_values.items[0] -> 00011110 == 30
    // at encoded_values.items[1] -> 01110111 == 119
    try testing.expect(encoded_values.items[0] == 30);
    try testing.expect(encoded_values.items[1] == 119);
}

test "encodeEliasGamma cannot encode zero value" {
    const allocator = std.testing.allocator;

    const vals = [_]u64{ 15, 7, 0, 3, 1 };
    var encoded_values = ArrayList(u8).empty;
    defer encoded_values.deinit(allocator);

    encodeEliasGamma(allocator, &vals, &encoded_values) catch |err| {
        try testing.expect(err == Error.UnsupportedInput);
        return;
    };
}

test "decodeEliasGamma can encode and decode simple values correctly" {
    const allocator = std.testing.allocator;

    const uncompressed_values = [_]u64{ 15, 7, 3, 1 };
    var encoded_values = ArrayList(u8).empty;
    defer encoded_values.deinit(allocator);
    try encodeEliasGamma(allocator, &uncompressed_values, &encoded_values);

    var decoded_values = ArrayList(u64).empty;
    defer decoded_values.deinit(allocator);
    try decodeEliasGamma(allocator, encoded_values.items, &decoded_values);

    for (decoded_values.items, 0..) |decoded_value, index| {
        try testing.expect(decoded_value == uncompressed_values[index]);
    }
}

test "decodeEliasGamma can encode and decode complex values correctly" {
    const allocator = std.testing.allocator;
    var uncompressed_values = ArrayList(u64).empty;
    defer uncompressed_values.deinit(allocator);

    const default_random = tester.getDefaultRandomGenerator();
    const number_of_tests = tester.generateNumberOfValues(default_random);
    for (0..number_of_tests) |_| {
        const value: u64 = tester.generateBoundRandomInteger(
            u64,
            1, // elias gamma is only defined for positive integers.
            tester.max_test_value,
            default_random,
        );

        try uncompressed_values.append(allocator, value);
    }

    var encoded_values = ArrayList(u8).empty;
    defer encoded_values.deinit(allocator);
    try encodeEliasGamma(allocator, uncompressed_values.items, &encoded_values);

    var decoded_values = ArrayList(u64).empty;
    defer decoded_values.deinit(allocator);
    try decodeEliasGamma(allocator, encoded_values.items, &decoded_values);

    for (decoded_values.items, 0..) |decoded_value, index| {
        try testing.expect(decoded_value == uncompressed_values.items[index]);
    }
}
