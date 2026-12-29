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

//! Implementation of the SHRINK algorithm from the paper
//! "Guoyou Sun, Panagiotis Karras, and Qi Zhang.
//! SHRINK: Data Compression by Semantic Extraction and Residuals Encoding.
//! arXiv:2410.06713, 2024.
//! https://arxiv.org/abs/2410.06713".
//!
//! This implementation reuses `shared_structs.SegmentMetadata` to represent cones
//! `(start_index, intercept = Theta, lower_bound_slope = Psi-, upper_bound_slope = Psi+)`
//! and shares Sim-Piece's segment merging, since both algorithms merge overlapping slope
//! intervals that share an origin.

const std = @import("std");
const math = std.math;
const mem = std.mem;
const testing = std.testing;
const ArrayList = std.ArrayList;
const Allocator = std.mem.Allocator;

const tersets = @import("../../tersets.zig");
const configuration = @import("../../configuration.zig");

const Method = tersets.Method;
const Error = tersets.Error;
const shared_structs = @import("../../utilities/shared_structs.zig");
const shared_functions = @import("../../utilities/shared_functions.zig");
const DiscretePoint = shared_structs.DiscretePoint;
const SegmentMetadata = shared_structs.SegmentMetadata;

const tester = @import("../../tester.zig");

/// Header fields from the residuals section of the compressed stream.
const ResidualsHeader = struct {
    /// The `residual_error_bound` used to quantize the residuals during compression.
    error_bound: f32,
    /// The minimum quantized residual value, used to shift residuals toward zero.
    minimum_residual: i64,
    /// The number of residuals stored (equal to the length of `uncompressed_values`).
    count: usize,
};

/// Compress `uncompressed_values` into `compressed_values` with SHRINK, using `allocator`.
/// `method_configuration` is a `configuration.ShrinkConfiguration`, else
/// `Error.InvalidConfiguration`. `uncompressed_values` must not be empty. Returns
/// `Error.UnsupportedInput` for non-finite or too large values and residuals.
pub fn compress(
    allocator: Allocator,
    uncompressed_values: []const f64,
    compressed_values: *ArrayList(u8),
    method_configuration: []const u8,
) Error!void {
    const parsed_configuration = try configuration.parse(
        allocator,
        configuration.ShrinkConfiguration,
        method_configuration,
    );

    // The paper allows several residual resolutions; TerseTS uses one bound for the whole series.
    const has_abs = parsed_configuration.abs_error_bound != null;
    const residual_bound = if (has_abs)
        parsed_configuration.abs_error_bound.?
    else
        parsed_configuration.residual_error_bound.?;
    const base_error_bound: f32 = if (has_abs)
        parsed_configuration.abs_error_bound.? * 2.0
    else
        parsed_configuration.base_error_bound.?;
    const lambda: f32 = parsed_configuration.lambda;

    // SHRINK Phase 1 (Section III-B, Algorithms 2-3): compute cones using a base error threshold
    // that adapts to local data fluctuation.
    // This is based on `computeSegmentsMetadata` from sim_piece.zig.
    var segments_metadata = ArrayList(SegmentMetadata).empty;
    defer segments_metadata.deinit(allocator);
    try computeAdaptiveSegmentsMetadata(
        allocator,
        uncompressed_values,
        &segments_metadata,
        base_error_bound,
        lambda,
    );

    // SHRINK Phase 2 (Section III-C, Algorithm 4): merge cones that share a quantized origin and
    // whose slope intervals overlap into the knowledge base. This step is identical to Sim-Piece's
    // segment-merging phase, so it is reused directly.
    var base_segments_metadata = ArrayList(SegmentMetadata).empty;
    defer base_segments_metadata.deinit(allocator);
    try shared_functions.mergeSegmentsMetadata(
        allocator,
        segments_metadata,
        &base_segments_metadata,
    );

    // Residuals are restored to the bucket midpoint, so the bucket spans twice the bound, less the
    // rounding of adding a residual to a value as large as the series holds.
    var largest_magnitude: f64 = 0;
    for (uncompressed_values) |value| largest_magnitude = @max(largest_magnitude, @abs(value));
    const spacing = math.nextAfter(f64, largest_magnitude, math.inf(f64)) - largest_magnitude;
    const usable_bound = @as(f64, residual_bound) - 2.0 * spacing;
    if (usable_bound <= 0) return Error.UnsupportedInput;
    const residual_bucket: f32 =
        @floatCast(shared_functions.createQuantizationBucket(@floatCast(usable_bound)));

    // SHRINK Phase 3 (Section III-D, Algorithms 5-6): pick a clean candidate slope per sub-base
    // segment and compute the residuals between the original values and the resulting line.
    var residuals = ArrayList(i64).empty;
    defer residuals.deinit(allocator);
    try computeResiduals(
        allocator,
        uncompressed_values,
        base_segments_metadata.items,
        residual_bound,
        residual_bucket,
        &residuals,
    );

    // Serialize the knowledge base followed by the quantized residual stream.
    try writeBase(
        allocator,
        base_segments_metadata.items,
        uncompressed_values.len,
        compressed_values,
    );
    try writeResiduals(allocator, residuals.items, residual_bucket, compressed_values);
}

/// Decompress SHRINK's `compressed_values` into `decompressed_values`, using `allocator`.
/// Returns `Error.CorruptedCompressedData` for a malformed stream.
pub fn decompress(
    allocator: Allocator,
    compressed_values: []const u8,
    decompressed_values: *ArrayList(f64),
) Error!void {
    var base_segments_metadata = ArrayList(SegmentMetadata).empty;
    defer base_segments_metadata.deinit(allocator);
    var offset: usize = 0;
    const series_length = try readBase(
        allocator,
        compressed_values,
        &offset,
        &base_segments_metadata,
    );

    var stored = ArrayList(u64).empty;
    defer stored.deinit(allocator);
    const header = try readResiduals(allocator, compressed_values, &offset, &stored);
    if (header.count != series_length) return Error.CorruptedCompressedData;

    var residuals = ArrayList(i64).empty;
    defer residuals.deinit(allocator);
    for (stored.items) |value| {
        const residual = math.cast(i64, @as(i128, value) + header.minimum_residual) orelse
            return Error.CorruptedCompressedData;
        try residuals.append(allocator, residual);
    }

    // Combine residuals and base segments.
    var current_index: usize = 0;
    for (0..base_segments_metadata.items.len) |segment_index| {
        const current_metadata = base_segments_metadata.items[segment_index];
        const next_start_index = if (segment_index + 1 < base_segments_metadata.items.len)
            base_segments_metadata.items[segment_index + 1].start_index
        else
            series_length;

        try decompressSegment(
            allocator,
            current_metadata,
            current_index,
            next_start_index,
            residuals.items,
            header.error_bound,
            decompressed_values,
        );
        current_index = next_start_index;
    }
}

/// Extracts `indices` and `coefficients` from SHRINK's `compressed_values`.
/// The compressed stream consists of a base section followed by a residuals section.
/// The base section encodes: a segment count (usize), for each segment: (start_index, intercept,
/// lower_bound_slope, upper_bound_slope), and the series length (usize).
/// The residuals section is laid out as `writeResiduals` documents.
/// The `indices` ArrayList stores the segment count, all start indices, the series length,
/// minimum_residual (ZigZag encoded, so it stays small), the residuals count, and the unpacked
/// shifted residuals.
/// A `coefficients` ArrayList stores the per-segment (intercept, lower_bound_slope,
/// upper_bound_slope) values and the residual_error_bound.
/// Any loss or misalignment of the indices may produce a stream that cannot be decompressed or
/// yields incorrect results. Only structural checks are performed by the underlying reader
/// functions. The caller must ensure semantic validity. If the compressed stream does not
/// follow the expected representation, `Error.CorruptedCompressedData` is returned.
/// The `allocator` handles the memory allocations of the output arrays.
/// Allocation errors are propagated.
pub fn extract(
    allocator: Allocator,
    compressed_values: []const u8,
    indices: *ArrayList(u64),
    coefficients: *ArrayList(f64),
) Error!void {

    // Extract the base segments.
    var base_segments_metadata = ArrayList(SegmentMetadata).empty;
    defer base_segments_metadata.deinit(allocator);
    var offset: usize = 0;
    const series_length = try readBase(
        allocator,
        compressed_values,
        &offset,
        &base_segments_metadata,
    );

    try indices.append(allocator, base_segments_metadata.items.len);
    for (base_segments_metadata.items) |segment| {
        try indices.append(allocator, segment.start_index);
        try coefficients.append(allocator, segment.intercept);
        try coefficients.append(allocator, segment.lower_bound_slope);
        try coefficients.append(allocator, segment.upper_bound_slope);
    }
    try indices.append(allocator, series_length);

    // Extract the residuals section.
    var stored = ArrayList(u64).empty;
    defer stored.deinit(allocator);
    const header = try readResiduals(allocator, compressed_values, &offset, &stored);

    try coefficients.append(allocator, @as(f64, @floatCast(header.error_bound)));
    try indices.append(allocator, shared_functions.encodeZigZag(header.minimum_residual));
    try indices.append(allocator, header.count);

    for (stored.items) |value| {
        try indices.append(allocator, value);
    }
}

/// Rebuild SHRINK's `compressed_values` from `indices` and `coefficients`, laid out as `extract`
/// documents, using `allocator`. Returns `Error.CorruptedCompressedData` if a value is missing or
/// left over. Segment geometry is checked by `decompress`, not here.
pub fn rebuild(
    allocator: Allocator,
    indices: []const u64,
    coefficients: []const f64,
    compressed_values: *ArrayList(u8),
) Error!void {
    if (indices.len < 4) return Error.CorruptedCompressedData;

    // Write the base section.
    const segments_count: usize = std.math.cast(usize, indices[0]) orelse
        return Error.CorruptedCompressedData;

    try shared_functions.appendValue(allocator, usize, segments_count, compressed_values);

    var indices_offset: usize = 1;
    var coefficients_offset: usize = 0;
    for (0..segments_count) |_| {
        if (indices.len - indices_offset < 1) return Error.CorruptedCompressedData;
        if (coefficients.len - coefficients_offset < 3) return Error.CorruptedCompressedData;

        const start_index = indices[indices_offset];
        indices_offset += 1;
        const intercept = coefficients[coefficients_offset];
        const lower_bound_slope = coefficients[coefficients_offset + 1];
        const upper_bound_slope = coefficients[coefficients_offset + 2];
        coefficients_offset += 3;

        try shared_functions.appendValue(allocator, usize, start_index, compressed_values);
        try shared_functions.appendValue(allocator, f64, intercept, compressed_values);
        try shared_functions.appendValue(allocator, f64, lower_bound_slope, compressed_values);
        try shared_functions.appendValue(allocator, f64, upper_bound_slope, compressed_values);
    }

    if (indices.len - indices_offset < 3) return Error.CorruptedCompressedData;
    if (coefficients.len - coefficients_offset < 1) return Error.CorruptedCompressedData;

    const series_length = indices[indices_offset];
    indices_offset += 1;
    try shared_functions.appendValue(allocator, usize, series_length, compressed_values);

    // Write the residuals section.
    const residual_error_bound: f64 = coefficients[coefficients_offset];
    const minimum_residual = shared_functions.decodeZigZag(indices[indices_offset]);
    indices_offset += 1;

    const residuals_count: usize = std.math.cast(usize, indices[indices_offset]) orelse
        return Error.CorruptedCompressedData;
    indices_offset += 1;

    // Every index and coefficient must be used.
    if (indices.len - indices_offset != residuals_count) return Error.CorruptedCompressedData;
    if (coefficients.len - coefficients_offset != 1) return Error.CorruptedCompressedData;

    try writeShiftedResiduals(
        allocator,
        indices[indices_offset..],
        minimum_residual,
        @floatCast(residual_error_bound),
        compressed_values,
    );
}

/// Minimum and maximum of a window that only moves forward, in amortized constant time per value.
const SlidingRange = struct {
    /// Indices of the candidate maxima and minima, in series order, from the two heads on.
    maxima: ArrayList(usize) = .empty,
    minima: ArrayList(usize) = .empty,
    maxima_head: usize = 0,
    minima_head: usize = 0,
    /// First index not yet added.
    next: usize = 0,

    /// Free the candidate lists with `allocator`.
    fn deinit(self: *SlidingRange, allocator: Allocator) void {
        self.maxima.deinit(allocator);
        self.minima.deinit(allocator);
    }

    /// Return max - min of `values[start..end]`, allocating with `allocator`. The window must not
    /// be empty, and neither `start` nor `end` may decrease between calls.
    fn advance(
        self: *SlidingRange,
        allocator: Allocator,
        values: []const f64,
        start: usize,
        end: usize,
    ) Error!f64 {
        self.next = @max(self.next, start);
        while (self.next < end) : (self.next += 1) {
            const value = values[self.next];
            while (self.maxima.items.len > self.maxima_head and
                values[self.maxima.items[self.maxima.items.len - 1]] <= value)
            {
                _ = self.maxima.pop();
            }
            while (self.minima.items.len > self.minima_head and
                values[self.minima.items[self.minima.items.len - 1]] >= value)
            {
                _ = self.minima.pop();
            }
            try self.maxima.append(allocator, self.next);
            try self.minima.append(allocator, self.next);
        }
        while (self.maxima.items[self.maxima_head] < start) self.maxima_head += 1;
        while (self.minima.items[self.minima_head] < start) self.minima_head += 1;
        return values[self.maxima.items[self.maxima_head]] -
            values[self.minima.items[self.minima_head]];
    }
};

/// SHRINK Phase 1. Computes the `segments_metadata` (cones) for `uncompressed_values` using an
/// adaptive base error threshold derived from `base_error_bound` and `lambda`. This mirrors
/// Sim-Piece's `computeSegmentsMetadata`, with the difference that the quantization step used at
/// the start of each new cone is recomputed per Eq. (4) of the SHRINK paper instead of staying
/// fixed for the whole series. `allocator` is used to allocate `segments_metadata`.
fn computeAdaptiveSegmentsMetadata(
    allocator: Allocator,
    uncompressed_values: []const f64,
    segments_metadata: *ArrayList(SegmentMetadata),
    base_error_bound: f32,
    lambda: f32,
) Error!void {

    // Reject NaN, infinities and values too large to keep their precision.
    for (uncompressed_values) |value| {
        if (!math.isFinite(value) or @abs(value) > tester.max_test_value) {
            return Error.UnsupportedInput;
        }
    }

    // Used for phase division.
    const global_range = computeRange(uncompressed_values);
    var window: SlidingRange = .{};
    defer window.deinit(allocator);

    var upper_bound_slope: f64 = math.floatMax(f64);
    var lower_bound_slope: f64 = -math.floatMax(f64);

    // Initialize the `start_point` with the first uncompressed value.
    var start_point: DiscretePoint = .{ .index = 0, .value = uncompressed_values[0] };

    var adaptive_error_bound = adaptiveErrorBound(
        base_error_bound,
        try window.advance(
            allocator,
            uncompressed_values,
            0,
            intervalEnd(uncompressed_values.len, 0, base_error_bound, lambda),
        ),
        global_range,
    );
    var quantized_intercept = shared_functions.quantizeFloor(
        uncompressed_values[0],
        adaptive_error_bound,
    );

    for (1..uncompressed_values.len) |current_index| {
        const end_point: DiscretePoint = .{
            .index = current_index,
            .value = uncompressed_values[current_index],
        };

        const segment_size: f64 = @floatFromInt(current_index - start_point.index);
        const upper_limit: f64 = upper_bound_slope * segment_size + quantized_intercept;
        const lower_limit: f64 = lower_bound_slope * segment_size + quantized_intercept;

        if ((upper_limit < (end_point.value - adaptive_error_bound)) or
            (lower_limit > (end_point.value + adaptive_error_bound)))
        {
            // The cone cannot be extended to include `end_point`. Close the current cone and
            // start a new one rooted at `end_point`.
            try segments_metadata.append(allocator, .{
                .start_index = start_point.index,
                .intercept = quantized_intercept,
                .upper_bound_slope = upper_bound_slope,
                .lower_bound_slope = lower_bound_slope,
            });

            start_point = end_point;
            adaptive_error_bound = adaptiveErrorBound(
                base_error_bound,
                try window.advance(
                    allocator,
                    uncompressed_values,
                    current_index,
                    intervalEnd(
                        uncompressed_values.len,
                        current_index,
                        base_error_bound,
                        lambda,
                    ),
                ),
                global_range,
            );
            quantized_intercept = shared_functions.quantizeFloor(
                start_point.value,
                adaptive_error_bound,
            );
            upper_bound_slope = math.floatMax(f64);
            lower_bound_slope = -math.floatMax(f64);
        } else {
            // The new point is within the upper and lower bounds. Update the bounds' slopes.
            const new_upper_bound_slope: f64 =
                (end_point.value + adaptive_error_bound - quantized_intercept) / segment_size;
            const new_lower_bound_slope: f64 =
                (end_point.value - adaptive_error_bound - quantized_intercept) / segment_size;

            if (end_point.value + adaptive_error_bound < upper_limit)
                upper_bound_slope = @max(new_upper_bound_slope, lower_bound_slope);
            if (end_point.value - adaptive_error_bound > lower_limit)
                lower_bound_slope = @min(new_lower_bound_slope, upper_bound_slope);
        }
    }

    const segment_size = uncompressed_values.len - start_point.index;
    if (segment_size > 0) {
        // Append the final segment.
        if (segment_size == 1) {
            upper_bound_slope = 0;
            lower_bound_slope = 0;
        }
        try segments_metadata.append(allocator, .{
            .start_index = start_point.index,
            .intercept = quantized_intercept,
            .upper_bound_slope = upper_bound_slope,
            .lower_bound_slope = lower_bound_slope,
        });
    }
}

/// Return max - min of the finite, non-empty `values`, used as Delta in Eq. (4).
fn computeRange(values: []const f64) f64 {
    var min_value = values[0];
    var max_value = values[0];
    for (values) |value| {
        min_value = @min(min_value, value);
        max_value = @max(max_value, value);
    }
    return max_value - min_value;
}

/// Return the end of the interval at `start_index` in a series of `series_length` values. Its
/// default length is `lambda * series_length * base_error_bound`, at least 1 (Algorithm 2).
fn intervalEnd(
    series_length: usize,
    start_index: usize,
    base_error_bound: f32,
    lambda: f32,
) usize {
    const default_interval_length: f64 = @as(f64, lambda) *
        @as(f64, @floatFromInt(series_length)) * @as(f64, base_error_bound);
    const remaining = series_length - start_index;
    // Compare before converting: the length can exceed any `usize`.
    if (default_interval_length >= @as(f64, @floatFromInt(remaining))) return series_length;
    return start_index + @max(1, @as(usize, @intFromFloat(default_interval_length)));
}

/// Return the adaptive base error bound of an interval (Eq. (4)): `base_error_bound` scaled by how
/// `interval_range` compares to `global_range`, the ranges of the interval and of the series.
fn adaptiveErrorBound(base_error_bound: f32, interval_range: f64, global_range: f64) f32 {
    // A constant series has no global range; treat its intervals as spanning all of it.
    const beta_i = if (global_range > 0) interval_range / global_range else 1.0;
    const exponent: f64 = (2.0 / 3.0) - beta_i;
    return @floatCast(@as(f64, base_error_bound) * @exp(exponent));
}

/// SHRINK Phase 3 (Section III-D). For each sub-base segment in `base_segments_metadata`, selects
/// a candidate slope (Algorithm 5) and computes the quantized residual (Algorithm 6, Eq. 6) for
/// every point covered by that segment. The residuals are appended, in series order, to
/// `residuals` as signed integers representing the quantization bucket index relative to the
/// segment's residual range, ready to be shifted by `minimum_residual` for storage.
/// `residual_error_bound` is the maximum error and `residual_bucket` the positive bucket width.
/// Returns `Error.UnsupportedInput` if a bucket index does not fit in an `i64`, or if a value
/// would decode outside the bound.
fn computeResiduals(
    allocator: Allocator,
    uncompressed_values: []const f64,
    base_segments_metadata: []const SegmentMetadata,
    residual_error_bound: f32,
    residual_bucket: f32,
    residuals: *ArrayList(i64),
) Error!void {
    for (0..base_segments_metadata.len) |segment_index| {
        const current_metadata = base_segments_metadata[segment_index];

        // Getting the interval.
        const next_start_index = if (segment_index + 1 < base_segments_metadata.len)
            base_segments_metadata[segment_index + 1].start_index
        else
            uncompressed_values.len;

        // Computing the slope.
        const slope = candidateSlope(
            current_metadata.lower_bound_slope,
            current_metadata.upper_bound_slope,
        );

        for (current_metadata.start_index..next_start_index) |i| {
            const predicted = slope * @as(f64, @floatFromInt(i - current_metadata.start_index)) +
                current_metadata.intercept;
            const residual = uncompressed_values[i] - predicted;

            // Section III-D, Eq. 6. The minimum quantized residual is subtracted in
            // `writeResiduals` to shift all values toward zero, matching the paper's approach.
            const bucket_index = @floor(residual / residual_bucket);
            // Also false for NaN.
            if (!(bucket_index >= -0x1p63 and bucket_index < 0x1p63)) return Error.UnsupportedInput;
            const quantized: i64 = @intFromFloat(bucket_index);

            // Never write a value that decodes outside the bound.
            const decoded = predicted + dequantizeResidual(quantized, residual_bucket);
            if (@abs(uncompressed_values[i] - decoded) > residual_error_bound) {
                return Error.UnsupportedInput;
            }
            try residuals.append(allocator, quantized);
        }
    }
}

/// SHRINK Algorithm 5 (Candidate Line Selection). Given the lower and upper slope bounds of a
/// sub-base segment, returns a "clean" candidate slope rather than the exact average, by
/// truncating to the longest common decimal prefix of `lower_bound_slope` and `upper_bound_slope`
/// when they share the same integer part, or to one decimal digit of their average otherwise.
fn candidateSlope(lower_bound_slope: f64, upper_bound_slope: f64) f64 {
    if (!math.isFinite(lower_bound_slope) or !math.isFinite(upper_bound_slope)) {
        if (math.isFinite(lower_bound_slope)) return lower_bound_slope;
        if (math.isFinite(upper_bound_slope)) return upper_bound_slope;
        return 0;
    }

    // Compare integer part (lead).
    const lead_lower_slope = @floor(lower_bound_slope);
    const lead_higher_slope = @floor(upper_bound_slope);
    if (lead_lower_slope != lead_higher_slope) {
        const average = (lower_bound_slope + upper_bound_slope) / 2.0;
        return @round(average * 10.0) / 10.0;
    }

    // Compare decimal part (tail).
    const decimal_base: f64 = 10.0;
    const tail_lo = lower_bound_slope - lead_lower_slope;
    const tail_hi = upper_bound_slope - lead_higher_slope;
    var scale: f64 = 1.0;
    for (0..5) |_| {
        const next_scale = scale * decimal_base;
        const digit_lo = @floor(tail_lo * next_scale) - @floor(tail_lo * scale) * decimal_base;
        const digit_hi = @floor(tail_hi * next_scale) - @floor(tail_hi * scale) * decimal_base;
        if (digit_lo != digit_hi) {
            const avg_digit = @round((digit_lo + digit_hi) / 2.0);
            const prefix = @floor(tail_lo * scale);
            const tail = (prefix * decimal_base + avg_digit) / next_scale;
            return lead_lower_slope + tail;
        }
        scale = next_scale;
    }
    // If everything matches within the defined precision compute the average directly.
    return (lower_bound_slope + upper_bound_slope) / 2.0;
}

/// Writes the knowledge `base_segments_metadata` to `compressed_values` prefixed by the
/// number of segments and followed by the total series length.
fn writeBase(
    allocator: Allocator,
    base_segments_metadata: []const SegmentMetadata,
    series_length: usize,
    compressed_values: *ArrayList(u8),
) Error!void {
    try shared_functions.appendValue(
        allocator,
        usize,
        base_segments_metadata.len,
        compressed_values,
    );
    for (base_segments_metadata) |segment_metadata| {
        try shared_functions.appendValue(
            allocator,
            usize,
            segment_metadata.start_index,
            compressed_values,
        );
        try shared_functions.appendValue(
            allocator,
            f64,
            segment_metadata.intercept,
            compressed_values,
        );
        try shared_functions.appendValue(
            allocator,
            f64,
            segment_metadata.lower_bound_slope,
            compressed_values,
        );
        try shared_functions.appendValue(
            allocator,
            f64,
            segment_metadata.upper_bound_slope,
            compressed_values,
        );
    }
    try shared_functions.appendValue(allocator, usize, series_length, compressed_values);
}

/// Read a `T` from `compressed_values` at `offset`, advancing it. Returns
/// `Error.CorruptedCompressedData` if the stream is too short.
fn readStreamValue(comptime T: type, compressed_values: []const u8, offset: *usize) Error!T {
    return shared_functions.readOffsetValue(T, compressed_values, offset) catch
        Error.CorruptedCompressedData;
}

/// Read the base written by `writeBase` from `compressed_values` at `offset` into
/// `base_segments_metadata`, using `allocator`, and return the series length. Segments must start
/// at 0 and strictly increase below that length, else `Error.CorruptedCompressedData`.
fn readBase(
    allocator: Allocator,
    compressed_values: []const u8,
    offset: *usize,
    base_segments_metadata: *ArrayList(SegmentMetadata),
) Error!usize {
    const segments_count = try readStreamValue(usize, compressed_values, offset);
    if (segments_count == 0) return Error.CorruptedCompressedData;
    var previous_start_index: usize = 0;
    for (0..segments_count) |segment_index| {
        const start_index = try readStreamValue(usize, compressed_values, offset);
        const is_ordered = if (segment_index == 0)
            start_index == 0
        else
            start_index > previous_start_index;
        if (!is_ordered) return Error.CorruptedCompressedData;
        previous_start_index = start_index;

        const intercept = try readStreamValue(f64, compressed_values, offset);
        const lower_bound_slope = try readStreamValue(f64, compressed_values, offset);
        const upper_bound_slope = try readStreamValue(f64, compressed_values, offset);
        try base_segments_metadata.append(allocator, .{
            .start_index = start_index,
            .intercept = intercept,
            .lower_bound_slope = lower_bound_slope,
            .upper_bound_slope = upper_bound_slope,
        });
    }
    const series_length = try readStreamValue(usize, compressed_values, offset);
    if (previous_start_index >= series_length) return Error.CorruptedCompressedData;
    return series_length;
}

/// Write the quantized `residuals` and their bucket width `residual_error_bound` to
/// `compressed_values`, using `allocator`. The minimum residual is subtracted from each, and the
/// results are written by `writeShiftedResiduals`.
fn writeResiduals(
    allocator: Allocator,
    residuals: []const i64,
    residual_error_bound: f32,
    compressed_values: *ArrayList(u8),
) Error!void {
    var minimum_residual: i64 = if (residuals.len > 0) residuals[0] else 0;
    for (residuals) |residual| {
        if (residual < minimum_residual) minimum_residual = residual;
    }

    var shifted_residuals = ArrayList(u64).empty;
    defer shifted_residuals.deinit(allocator);
    for (residuals) |residual| {
        // The difference of two `i64` can exceed `i64` but always fits `u64`.
        try shifted_residuals.append(
            allocator,
            @intCast(@as(i128, residual) - minimum_residual),
        );
    }

    try writeShiftedResiduals(
        allocator,
        shifted_residuals.items,
        minimum_residual,
        residual_error_bound,
        compressed_values,
    );
}

/// Append the residuals section to `compressed_values`, using `allocator`:
/// `[residual_error_bound: f32][minimum_residual: i64][count: usize][bit_width: u8]`, then each
/// value of `shifted_residuals` in `bit_width` bits, the last byte padded with zeros. The width
/// is at least 1, so the stream length bounds the count.
fn writeShiftedResiduals(
    allocator: Allocator,
    shifted_residuals: []const u64,
    minimum_residual: i64,
    residual_error_bound: f32,
    compressed_values: *ArrayList(u8),
) Error!void {
    var largest: u64 = 0;
    for (shifted_residuals) |value| largest = @max(largest, value);
    const bit_width: u8 = @max(1, shared_functions.bitsNeededUnsigned(largest));

    try shared_functions.appendValue(allocator, f32, residual_error_bound, compressed_values);
    try shared_functions.appendValue(allocator, i64, minimum_residual, compressed_values);
    try shared_functions.appendValue(allocator, usize, shifted_residuals.len, compressed_values);
    try shared_functions.appendValue(allocator, u8, bit_width, compressed_values);

    var bit_writer = try shared_structs.BulkBitWriter.init(allocator, compressed_values);
    for (shifted_residuals) |value| try bit_writer.writeBits(value, bit_width);
    try bit_writer.flushBits();
}

/// Read the residuals section from `compressed_values` at `offset`, appending the shifted values
/// to `stored` with `allocator`, and return the header. Returns `Error.CorruptedCompressedData`
/// for a bad bit width or a truncated stream.
fn readResiduals(
    allocator: Allocator,
    compressed_values: []const u8,
    offset: *usize,
    stored: *ArrayList(u64),
) Error!ResidualsHeader {
    const error_bound = try readStreamValue(f32, compressed_values, offset);
    const minimum_residual = try readStreamValue(i64, compressed_values, offset);
    const count = try readStreamValue(usize, compressed_values, offset);
    const bit_width = try readStreamValue(u8, compressed_values, offset);
    if (bit_width == 0 or bit_width > 64) return Error.CorruptedCompressedData;

    const bit_count = math.mul(usize, count, bit_width) catch
        return Error.CorruptedCompressedData;
    const byte_count = bit_count / 8 + @intFromBool(bit_count % 8 != 0);
    if (byte_count > compressed_values.len - offset.*) return Error.CorruptedCompressedData;

    var bit_reader = shared_structs.BulkBitReader.init(compressed_values[offset.*..]);
    for (0..count) |_| {
        const value = bit_reader.readBitsNoEof(u64, bit_width) catch
            return Error.CorruptedCompressedData;
        try stored.append(allocator, value);
    }
    offset.* += byte_count;
    return .{ .error_bound = error_bound, .minimum_residual = minimum_residual, .count = count };
}

/// Reconstructs the decompressed values for indices `[start_index, end_index)` covered by
/// `segment_metadata`, evaluating the base linear approximation and adding back the dequantized
/// residual at each point.
fn decompressSegment(
    allocator: Allocator,
    segment_metadata: SegmentMetadata,
    start_index: usize,
    end_index: usize,
    residuals: []const i64,
    residual_error_bound: f32,
    decompressed_values: *ArrayList(f64),
) Error!void {
    const slope = candidateSlope(
        segment_metadata.lower_bound_slope,
        segment_metadata.upper_bound_slope,
    );
    for (start_index..end_index) |i| {
        // Semantic part.
        const base_value = slope * @as(f64, @floatFromInt(
            i - segment_metadata.start_index,
        )) + segment_metadata.intercept;

        // Residual part.
        const decompressed_value = base_value +
            dequantizeResidual(residuals[i], residual_error_bound);

        try decompressed_values.append(allocator, decompressed_value);
    }
}

/// Reverses the quantization performed in `computeResiduals`. `quantized_residual` is the signed
/// bucket index produced by `@floor(residual / residual_error_bound)`, and `residual_error_bound`
/// is the same bound used to quantize it. Returns the dequantized residual as the midpoint of the
/// bucket.
fn dequantizeResidual(quantized_residual: i64, residual_error_bound: f32) f64 {
    const bucket: f64 = @as(f64, @floatFromInt(quantized_residual)) * residual_error_bound;
    return bucket + (@as(f64, residual_error_bound) / 2.0);
}

test "SHRINK bit-packs shifted residuals" {
    const allocator = testing.allocator;
    const residuals = [_]i64{ -4, -1, -4, 3 };
    const expected_stored = [_]u64{ 0, 3, 0, 7 };

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    try writeResiduals(allocator, &residuals, 0.25, &compressed_values);

    // The largest shifted value, 7, needs 3 bits, so 4 values fill 2 bytes.
    const expected_size = @sizeOf(f32) + @sizeOf(i64) + @sizeOf(usize) + @sizeOf(u8) + 2;
    try testing.expectEqual(expected_size, compressed_values.items.len);

    var stored = ArrayList(u64).empty;
    defer stored.deinit(allocator);
    var offset: usize = 0;
    const header = try readResiduals(allocator, compressed_values.items, &offset, &stored);

    try testing.expectEqual(@as(f32, 0.25), header.error_bound);
    try testing.expectEqual(@as(i64, -4), header.minimum_residual);
    try testing.expectEqual(residuals.len, header.count);
    try testing.expectEqualSlices(u64, &expected_stored, stored.items);
    try testing.expectEqual(compressed_values.items.len, offset);
}

test "candidateSlope matches the paper's worked example" {
    const slope = candidateSlope(0.12385382076923077, 0.12389554722222222);
    try testing.expect(@abs(slope - 0.12387) < 1e-5);
}

test "candidateSlope handles unbounded cones from single-point segments" {
    try testing.expectEqual(@as(f64, 0), candidateSlope(0, 0));
}

test "SHRINK cannot compress NaN values" {
    const allocator = testing.allocator;

    const uncompressed_values = &[4]f64{ 19.0, 48.0, math.nan(f64), 3.0 };

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    const method_configuration =
        \\ {"abs_error_bound": 0.01, "lambda": 0.01}
    ;

    try testing.expectError(
        Error.UnsupportedInput,
        compress(allocator, uncompressed_values, &compressed_values, method_configuration),
    );
}

test "SHRINK handles a single-point series" {
    const allocator = testing.allocator;

    const uncompressed_values = &[_]f64{42.5};

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    const method_configuration =
        \\ {"base_error_bound": 0.02, "residual_error_bound": 0.01, "lambda": 0.1}
    ;

    try compress(allocator, uncompressed_values, &compressed_values, method_configuration);

    var decompressed_values = ArrayList(f64).empty;
    defer decompressed_values.deinit(allocator);
    try decompress(allocator, compressed_values.items, &decompressed_values);

    try testing.expectEqual(@as(usize, 1), decompressed_values.items.len);
    try testing.expect(@abs(decompressed_values.items[0] - 42.5) <= 0.1);
}

test "SHRINK can compress and decompress bounded values with positive error bound" {
    const allocator = testing.allocator;
    const data_distributions = &[_]tester.DataDistribution{
        .LinearFunctions,
        .BoundedRandomValues,
        .SinusoidalFunction,
    };

    // Check SHRINK on generated data with positive error bounds.
    try tester.testErrorBoundedCompressionMethod(
        allocator,
        Method.Shrink,
        data_distributions,
    );
}

test "SHRINK handles a constant series exactly" {
    const allocator = testing.allocator;

    var uncompressed_values: [50]f64 = undefined;
    for (0..50) |i| uncompressed_values[i] = 7.0;

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    const method_configuration =
        \\ {"base_error_bound": 0.0002, "residual_error_bound": 0.0001, "lambda": 0.1}
    ;

    try compress(allocator, &uncompressed_values, &compressed_values, method_configuration);

    var decompressed_values = ArrayList(f64).empty;
    defer decompressed_values.deinit(allocator);
    try decompress(allocator, compressed_values.items, &decompressed_values);

    try testing.expectEqual(uncompressed_values.len, decompressed_values.items.len);
    for (decompressed_values.items) |value| {
        try testing.expect(@abs(value - 7.0) <= 1e-4);
    }
}

test "SHRINK round trip preserves length for a noisy sinusoid with residual correction" {
    const allocator = testing.allocator;
    var uncompressed_values: [200]f64 = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    for (0..200) |i| {
        const t: f64 = @as(f64, @floatFromInt(i));
        const signal: f64 = 5.0 * @sin(t * 0.1) + 2.0 * @cos(t * 0.05);
        const noise: f64 = (random.float(f64) - 0.5) * 2.0;
        uncompressed_values[i] = signal + noise;
    }
    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    const method_configuration =
        \\ {"base_error_bound": 0.3, "residual_error_bound": 0.15, "lambda": 0.1}
    ;
    try compress(allocator, &uncompressed_values, &compressed_values, method_configuration);
    var decompressed_values = ArrayList(f64).empty;
    defer decompressed_values.deinit(allocator);
    try decompress(allocator, compressed_values.items, &decompressed_values);
    try testing.expectEqual(uncompressed_values.len, decompressed_values.items.len);

    var max_error: f64 = 0.0;
    for (uncompressed_values, decompressed_values.items) |original, decompressed| {
        const err = @abs(original - decompressed);
        max_error = @max(max_error, err);
    }
    try testing.expect(max_error <= 0.15 + 1e-6);
}

test "SHRINK rejects lambda greater than 1.0" {
    const allocator = testing.allocator;

    const uncompressed_values = &[5]f64{ 1.0, 2.0, 3.0, 4.0, 5.0 };

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    const method_configuration =
        \\ {"base_error_bound": 0.02, "residual_error_bound": 0.01, "lambda": 1.5}
    ;

    try testing.expectError(Error.InvalidConfiguration, compress(
        allocator,
        uncompressed_values,
        &compressed_values,
        method_configuration,
    ));
}

test "SHRINK rejects negative error_bound" {
    const allocator = testing.allocator;

    const uncompressed_values = &[4]f64{ 19.0, 48.0, 28.0, 3.0 };

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    const method_configuration =
        \\ {"abs_error_bound": -0.01, "lambda": 0.05}
    ;

    try testing.expectError(Error.InvalidConfiguration, compress(
        allocator,
        uncompressed_values,
        &compressed_values,
        method_configuration,
    ));
}

test "SHRINK rejects error_bound of zero" {
    const allocator = testing.allocator;

    const uncompressed_values = &[4]f64{ 19.0, 48.0, 28.0, 3.0 };

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    const method_configuration =
        \\ {"abs_error_bound": 0.0, "lambda": 0.05}
    ;

    try testing.expectError(Error.InvalidConfiguration, compress(
        allocator,
        uncompressed_values,
        &compressed_values,
        method_configuration,
    ));
}

test "SHRINK candidateSlope stays within cone bounds across a range of inputs" {
    const pairs = [_][2]f64{
        .{ 0.1, 0.9 },
        .{ -0.5, 0.5 },
        .{ 1.999, 2.001 },
        .{ 0.94, 1.03 },
        .{ -2.2, -1.8 },
        .{ 0.0001, 0.0009 },
    };
    for (pairs) |pair| {
        const slope = candidateSlope(pair[0], pair[1]);
        try testing.expect(slope >= pair[0] - 1e-9);
        try testing.expect(slope <= pair[1] + 1e-9);
    }
}

test "SHRINK rejects infinite and oversized values at any position" {
    const allocator = testing.allocator;
    for ([_]f64{ math.inf(f64), -math.inf(f64), 1e308, -1e308 }) |bad_value| {
        var compressed_values = ArrayList(u8).empty;
        defer compressed_values.deinit(allocator);
        try testing.expectError(Error.UnsupportedInput, compress(
            allocator,
            &[_]f64{ 0, bad_value },
            &compressed_values,
            \\ {"abs_error_bound": 0.1}
            ,
        ));
    }
}

test "SHRINK handles extreme error bounds without overflowing" {
    const allocator = testing.allocator;
    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);

    // An interval longer than any `usize`.
    try compress(allocator, &[_]f64{ 1, 2 }, &compressed_values,
        \\ {"base_error_bound": 1e30, "residual_error_bound": 0.1}
    );

    // A bucket index outside `i64`.
    try testing.expectError(Error.UnsupportedInput, compress(
        allocator,
        &[_]f64{ 0.123, 1.456 },
        &compressed_values,
        \\ {"base_error_bound": 0.5, "residual_error_bound": 1e-30}
        ,
    ));

    // Bucket indices that fit in `i64` while their difference does not.
    compressed_values.clearRetainingCapacity();
    try writeResiduals(
        allocator,
        &[_]i64{ math.maxInt(i64), math.minInt(i64) },
        1,
        &compressed_values,
    );
    var stored = ArrayList(u64).empty;
    defer stored.deinit(allocator);
    var offset: usize = 0;
    _ = try readResiduals(allocator, compressed_values.items, &offset, &stored);
    try testing.expectEqualSlices(u64, &[_]u64{ math.maxInt(u64), 0 }, stored.items);
}

test "SHRINK sliding range matches a full scan" {
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const random = prng.random();

    var values: [300]f64 = undefined;
    for (&values) |*value| value.* = random.float(f64);

    for ([_]usize{ 1, 7, 64, 300 }) |length| {
        var window: SlidingRange = .{};
        defer window.deinit(allocator);
        var start: usize = 0;
        while (start < values.len) : (start += random.intRangeAtMost(usize, 1, 90)) {
            const end = @min(values.len, start + length);
            try testing.expectEqual(
                computeRange(values[start..end]),
                try window.advance(allocator, &values, start, end),
            );
        }
    }
}

test "SHRINK adaptive error bound stays positive for small amplitudes" {
    try testing.expect(adaptiveErrorBound(0.1, 0, 1e-12) > 0.1);
}

test "SHRINK stores constant data below its raw size" {
    const allocator = testing.allocator;
    var uncompressed_values: [500]f64 = undefined;
    @memset(&uncompressed_values, 7.0);

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    try compress(allocator, &uncompressed_values, &compressed_values,
        \\ {"abs_error_bound": 0.1}
    );

    try testing.expect(compressed_values.items.len < uncompressed_values.len);
}

test "SHRINK rejects malformed streams" {
    const allocator = testing.allocator;
    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    try compress(allocator, &[_]f64{ 1, 5, 2, 8, 3 }, &compressed_values,
        \\ {"abs_error_bound": 0.1}
    );

    var decompressed_values = ArrayList(f64).empty;
    defer decompressed_values.deinit(allocator);
    for (0..compressed_values.items.len) |length| {
        decompressed_values.clearRetainingCapacity();
        try testing.expectError(
            Error.CorruptedCompressedData,
            decompress(allocator, compressed_values.items[0..length], &decompressed_values),
        );
    }

    // Offsets follow `writeBase` and `writeShiftedResiduals`.
    const segments_count: usize = @intCast(
        mem.readInt(u64, compressed_values.items[0..8], .little),
    );
    const series_length_offset = 8 + segments_count * 32;
    const count_offset = series_length_offset + 8 + 4 + 8;
    const corruptions = [_]struct { offset: usize, byte: u8 }{
        .{ .offset = 0, .byte = 0 }, // No segments.
        .{ .offset = 8, .byte = 1 }, // First segment does not start at 0.
        .{ .offset = series_length_offset, .byte = 6 }, // Fewer residuals than values.
        .{ .offset = count_offset, .byte = 4 }, // Residual count below the series length.
        .{ .offset = count_offset + 8, .byte = 0 }, // Bit width too small.
        .{ .offset = count_offset + 8, .byte = 65 }, // Bit width too large.
    };
    for (corruptions) |corruption| {
        const corrupted = try allocator.dupe(u8, compressed_values.items);
        defer allocator.free(corrupted);
        corrupted[corruption.offset] = corruption.byte;
        decompressed_values.clearRetainingCapacity();
        try testing.expectError(
            Error.CorruptedCompressedData,
            decompress(allocator, corrupted, &decompressed_values),
        );
    }
}

test "SHRINK rebuild requires exactly the extracted arrays" {
    const allocator = testing.allocator;
    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    try compress(allocator, &[_]f64{ 1, 5, 2, 8, 3 }, &compressed_values,
        \\ {"abs_error_bound": 0.1}
    );

    var indices = ArrayList(u64).empty;
    defer indices.deinit(allocator);
    var coefficients = ArrayList(f64).empty;
    defer coefficients.deinit(allocator);
    try extract(allocator, compressed_values.items, &indices, &coefficients);

    var rebuilt_values = ArrayList(u8).empty;
    defer rebuilt_values.deinit(allocator);
    try rebuild(allocator, indices.items, coefficients.items, &rebuilt_values);
    try testing.expectEqualSlices(u8, compressed_values.items, rebuilt_values.items);

    try indices.append(allocator, 0);
    try coefficients.append(allocator, 0);
    const index_count = indices.items.len - 1;
    const coefficient_count = coefficients.items.len - 1;
    const wrong_lengths = [_][2]usize{
        .{ index_count - 1, coefficient_count },
        .{ index_count + 1, coefficient_count },
        .{ index_count, coefficient_count - 1 },
        .{ index_count, coefficient_count + 1 },
    };
    for (wrong_lengths) |lengths| {
        rebuilt_values.clearRetainingCapacity();
        try testing.expectError(Error.CorruptedCompressedData, rebuild(
            allocator,
            indices.items[0..lengths[0]],
            coefficients.items[0..lengths[1]],
            &rebuilt_values,
        ));
    }
}

test "SHRINK rebuilds from indices converted to f64 and back" {
    const allocator = testing.allocator;
    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    // The falling values leave negative residuals, so the minimum residual is negative.
    try compress(allocator, &[_]f64{ 9, 4, 7, 1, 3 }, &compressed_values,
        \\ {"abs_error_bound": 0.1}
    );

    var indices = ArrayList(u64).empty;
    defer indices.deinit(allocator);
    var coefficients = ArrayList(f64).empty;
    defer coefficients.deinit(allocator);
    try extract(allocator, compressed_values.items, &indices, &coefficients);

    var offset: usize = 0;
    var base_segments_metadata = ArrayList(SegmentMetadata).empty;
    defer base_segments_metadata.deinit(allocator);
    _ = try readBase(allocator, compressed_values.items, &offset, &base_segments_metadata);
    var stored = ArrayList(u64).empty;
    defer stored.deinit(allocator);
    const header = try readResiduals(allocator, compressed_values.items, &offset, &stored);
    try testing.expect(header.minimum_residual < 0);

    // Other TerseTS methods take `f64`, so combining them converts the indices by value.
    for (indices.items) |*index| {
        const as_float: f64 = @floatFromInt(index.*);
        index.* = @intFromFloat(as_float);
    }

    var rebuilt_values = ArrayList(u8).empty;
    defer rebuilt_values.deinit(allocator);
    try rebuild(allocator, indices.items, coefficients.items, &rebuilt_values);
    try testing.expectEqualSlices(u8, compressed_values.items, rebuilt_values.items);
}

test "SHRINK keeps the error bound where f64 spacing is coarse" {
    const allocator = testing.allocator;
    // Near 7e13 neighbouring `f64` values are 0.0156 apart, far more than the bucket's margin.
    var prng = std.Random.DefaultPrng.init(3);
    const random = prng.random();
    var uncompressed_values: [20000]f64 = undefined;
    for (&uncompressed_values) |*value| value.* = -7.2e13 + random.float(f64) * 1e9;

    var compressed_values = ArrayList(u8).empty;
    defer compressed_values.deinit(allocator);
    try compress(allocator, &uncompressed_values, &compressed_values,
        \\ {"abs_error_bound": 0.5261748}
    );
    var decompressed_values = ArrayList(f64).empty;
    defer decompressed_values.deinit(allocator);
    try decompress(allocator, compressed_values.items, &decompressed_values);

    for (uncompressed_values, decompressed_values.items) |original, decompressed| {
        try testing.expect(@abs(original - decompressed) <= @as(f32, 0.5261748));
    }
}
