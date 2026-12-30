// Copyright 2024 TerseTS Contributors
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

//! Provides a C-API for TerseTS.

const std = @import("std");
const math = std.math;
const testing = std.testing;
const mem = std.mem;
const ArrayList = std.ArrayList;

const tersets = @import("tersets.zig");
const Error = tersets.Error;
const Method = tersets.Method;

/// Global memory allocator used by tersets.
const allocator = std.heap.smp_allocator;

/// A pointer to uncompressed values and the number of values.
pub const UncompressedValues = Array(f64);

/// A pointer to compressed values and the number of bytes.
pub const CompressedValues = Array(u8);

/// A pointer to indices and the number of them.
pub const Indices = Array(usize);

/// A pointer to coefficients and the number of them.
pub const Coefficients = Array(f64);

/// Compress `uncompressed_values` to `compressed_values` using `method` according to
/// `configuration`. The Heap Allocator `allocator` is passed as a parameter to TerseTS for memory
/// management in the compression methods. On success zero is returned, and the following non-zero
/// values are returned on errors:
/// - 1) Unknown compression method.
/// - 2) Unsupported input.
/// - 3) Invalid configuration.
/// - 4) Corrupted compressed data.
/// - 5) Item not found.
/// - 6) Empty convex hull.
/// - 7) Empty queue.
/// - 8) Byte stream error.
/// - 9) Unsupported method.
/// - 10) Out of memory.
/// - 11) Write failed.
export fn compress(
    uncompressed_values: UncompressedValues,
    compressed_values: *CompressedValues,
    method_index: u8,
    configuration: [*:0]const u8,
) i32 {
    // Returning 1 is equivalent to returning Error.UnknownMethod.
    if (method_index > tersets.getMaxMethodIndex()) return 1;

    const uncompressed_values_slice = uncompressed_values.data[0..uncompressed_values.len];
    const configuration_slice: []const u8 = mem.span(configuration);
    const method: Method = @fromBackingInt(@intCast(method_index));

    var compressed_values_array_list = tersets.compress(
        allocator,
        uncompressed_values_slice,
        method,
        configuration_slice,
    ) catch |err| return errorToIndex(err);

    // Convert the ArrayList into an owned slice with exact length. This call allocates a new buffer
    // of size `len` and transfers ownership of the data from the ArrayList to the caller. Without
    // this step, freeing later with `len` instead of `capacity` would corrupt the allocator.
    defer compressed_values_array_list.deinit(allocator); // Prevent memory leaks if toOwnedSlice() fail.
    const compressed_values_slice = compressed_values_array_list.toOwnedSlice(allocator) catch |err| return errorToIndex(err);

    compressed_values.data = compressed_values_slice.ptr;
    compressed_values.len = compressed_values_slice.len;

    return 0;
}

/// Decompress `compressed_values` to `decompressed_values`. The method is encoded in the last byte
/// of `compressed_values`. The Heap Allocator `allocator` is passed as a parameter to tersets for
/// memory management in the decompression methods. On success zero is returned, and the following
/// non-zero values are returned on errors:
/// - 1) Unknown compression method.
/// - 2) Unsupported input.
/// - 3) Invalid configuration.
/// - 4) Corrupted compressed data.
/// - 5) Item not found.
/// - 6) Empty convex hull.
/// - 7) Empty queue.
/// - 8) Byte stream error.
/// - 9) Unsupported method.
/// - 10) Out of memory.
/// - 11) Write failed.
export fn decompress(
    compressed_values: CompressedValues,
    decompressed_values: *UncompressedValues,
) i32 {
    const compressed_values_slice = compressed_values.data[0..compressed_values.len];

    var decompressed_values_array_list = tersets.decompress(
        allocator,
        compressed_values_slice,
    ) catch |err| return errorToIndex(err);

    // Convert the ArrayList into an owned slice with exact length. This call allocates a new buffer
    // of size `len` and transfers ownership of the data from the ArrayList to the caller. Without
    // this step, freeing later with `len` instead of `capacity` would corrupt the allocator.
    defer decompressed_values_array_list.deinit(allocator); // Prevent memory leaks if toOwnedSlice() fail.
    const decompressed_values_slice = decompressed_values_array_list.toOwnedSlice(allocator) catch |err| return errorToIndex(err);

    decompressed_values.data = decompressed_values_slice.ptr;
    decompressed_values.len = decompressed_values_slice.len;

    return 0;
}

/// Extracts indices and coefficients from `compressed_values` using the method encoded in the last byte.
/// On success, fills `indices` and `coefficients` with extracted values. Extraction layouts depend on
/// the compression method; see `extractors.zig` for details. On success zero is returned, and the following
/// non-zero values are returned on errors:
/// - 1) Unknown compression method.
/// - 2) Unsupported input.
/// - 3) Invalid configuration.
/// - 4) Corrupted compressed data.
/// - 5) Item not found.
/// - 6) Empty convex hull.
/// - 7) Empty queue.
/// - 8) Byte stream error.
/// - 9) Unsupported method.
/// - 10) Out of memory.
/// - 11) Write failed.
export fn extract(
    compressed_values: CompressedValues,
    indices: *Indices,
    coefficients: *Coefficients,
) i32 {
    const compressed_values_slice = compressed_values.data[0..compressed_values.len];
    if (compressed_values_slice.len == 0) return 2;

    var indices_array_list = ArrayList(u64).empty;
    defer indices_array_list.deinit(allocator); // Prevent memory leaks if extract() fail.
    var coefficients_array_list = ArrayList(f64).empty;
    defer coefficients_array_list.deinit(allocator); // Prevent memory leaks if extract() fail.

    // Return indices and coefficients together. We need to put the size of indices at front in a
    // u32 to split the values.
    tersets.extract(
        allocator,
        compressed_values_slice,
        &indices_array_list,
        &coefficients_array_list,
    ) catch |e| return errorToIndex(e);

    const indices_slice = indices_array_list.toOwnedSlice(allocator) catch |err| return errorToIndex(err);
    indices.data = indices_slice.ptr;
    indices.len = indices_slice.len;

    const coefficients_slice = coefficients_array_list.toOwnedSlice(allocator) catch |err| return errorToIndex(err);
    coefficients.data = coefficients_slice.ptr;
    coefficients.len = coefficients_slice.len;

    return 0;
}

/// Create a compressed buffer from provided indices and coefficients, using the specified method.
/// On success, fills `compressed_values` with the rebuilt compressed values and the method byte.
/// Input values must match the expected layout for the method; see `extractors.zig` for details.
/// On success zero is returned, and the following non-zero values are returned on errors:
/// - 1) Unknown compression method.
/// - 2) Unsupported input.
/// - 3) Invalid configuration.
/// - 4) Corrupted compressed data.
/// - 5) Item not found.
/// - 6) Empty convex hull.
/// - 7) Empty queue.
/// - 8) Byte stream error.
/// - 9) Unsupported method.
/// - 10) Out of memory.
/// - 11) Write failed.
export fn rebuild(
    indices_values: Indices,
    coefficients: Coefficients,
    compressed_values: *CompressedValues,
    method_index: u8,
) i32 {
    // Returning 1 is equivalent to returning Error.UnknownMethod.
    if (method_index > tersets.getMaxMethodIndex()) return 1;

    const indices_slices = indices_values.data[0..indices_values.len];
    const coefficients_slices = coefficients.data[0..coefficients.len];
    const method: Method = @fromBackingInt(@intCast(method_index));

    var compressed_values_array_list = tersets.rebuild(
        allocator,
        indices_slices,
        coefficients_slices,
        method,
    ) catch |e| return errorToIndex(e);
    defer compressed_values_array_list.deinit(allocator); //Prevent memory leaks if rebuild fails.

    const compressed_values_slice = compressed_values_array_list.toOwnedSlice(allocator) catch |err| return errorToIndex(err);

    compressed_values.data = compressed_values_slice.ptr;
    compressed_values.len = compressed_values_slice.len;

    return 0;
}

/// Frees a `compressed_values` buffer previously produced by `compress`.
/// This function is designed to be used by the non-Zig language bindings.
/// If used independently, ensure that the actual allocated size of
/// `compressed_values.data` must matches the value stored in `compressed_values.len`.
/// A mismatch between these will corrupt the memory allocator state.
export fn freeCompressedValues(compressed_values: *CompressedValues) void {
    freeArray(CompressedValues, compressed_values);
}

/// Frees an `uncompressed_values` buffer previously produced by `decompress`.
/// This function is designed to be used by the non-Zig language bindings.
/// `uncompressed_values.data` must matches the value stored in `uncompressed_values.len`.
/// A mismatch between these will corrupt the memory allocator state.
export fn freeUncompressedValues(uncompressed_values: *UncompressedValues) void {
    freeArray(UncompressedValues, uncompressed_values);
}

/// Frees a `indices` buffer previously produced by `extract`.
/// This function is designed to be used by the non-Zig language bindings.
/// `indices.data` muts matches the value stored in `indices.len`.
/// A mismatch between these will corrupt the memory allocator state.
export fn freeIndices(indices: *Indices) void {
    freeArray(Indices, indices);
}

/// Frees a `coefficients` buffer previously produced by `extract`.
/// This function is designed to be used by the non-Zig language bindings.
/// `coefficients.data` must matches the value stored in `coefficients.len`.
/// A mismatch between these will corrupt the memory allocator state.
export fn freeCoefficients(coefficients: *Coefficients) void {
    freeArray(Coefficients, coefficients);
}

/// Frees an `array` struct previously produced by the TerseTS library. This function is an
/// internal helper used by the exported `free*` functions for the non-Zig language bindings.
/// It checks the `Type` at compile time to ensure only supported types are freed.
/// If the `array.len` is zero, it indicates that the memory has already been freed.
fn freeArray(comptime Type: type, array: *Type) void {
    if (Type != CompressedValues and Type != UncompressedValues and
        Type != Coefficients and Type != Indices)
    {
        @compileError("freeArray: unsuported Type"); // Invalid type for freeing array.
    }
    if (array.len != 0) {
        allocator.free(array.data[0..array.len]);
        array.len = 0; // Mark it as freed.
    }
}

/// `Array` is a pointer to values of type `data_type` and the number of values.
fn Array(comptime data_type: type) type {
    return extern struct { data: [*]const data_type, len: usize };
}

// Convert `err` to an `i32` as is not guaranteed to be stable `@intFromError`.
fn errorToIndex(err: Error) i32 {
    switch (err) {
        Error.UnknownMethod => return 1,
        Error.UnsupportedInput => return 2,
        Error.InvalidConfiguration => return 3,
        Error.CorruptedCompressedData => return 4,
        Error.ItemNotFound => return 5,
        Error.EmptyConvexHull => return 6,
        Error.EmptyQueue => return 7,
        Error.ByteStreamError => return 8,
        Error.UnsupportedMethod => return 9,
        Error.OutOfMemory => return 10,
        Error.WriteFailed => return 11,
    }
}

test "method enum must match method constants" {
    try testing.expectEqual(@backingInt(tersets.Method.Uncompressed), 0);
    try testing.expectEqual(@backingInt(tersets.Method.PoorMansCompressionMidrange), 1);
    try testing.expectEqual(@backingInt(tersets.Method.PoorMansCompressionMean), 2);
    try testing.expectEqual(@backingInt(tersets.Method.SwingFilter), 3);
    try testing.expectEqual(@backingInt(tersets.Method.SwingFilterDisconnected), 4);
    try testing.expectEqual(@backingInt(tersets.Method.SlideFilter), 5);
    try testing.expectEqual(@backingInt(tersets.Method.SimPiece), 6);
    try testing.expectEqual(@backingInt(tersets.Method.PiecewiseConstantHistogram), 7);
    try testing.expectEqual(@backingInt(tersets.Method.PiecewiseLinearHistogram), 8);
    try testing.expectEqual(@backingInt(tersets.Method.ABCLinearApproximation), 9);
    try testing.expectEqual(@backingInt(tersets.Method.VisvalingamWhyatt), 10);
    try testing.expectEqual(@backingInt(tersets.Method.SlidingWindow), 11);
    try testing.expectEqual(@backingInt(tersets.Method.BottomUp), 12);
    try testing.expectEqual(@backingInt(tersets.Method.MixPiece), 13);
    try testing.expectEqual(@backingInt(tersets.Method.BitPackedQuantization), 14);
    try testing.expectEqual(@backingInt(tersets.Method.RunLengthEncoding), 15);
    try testing.expectEqual(@backingInt(tersets.Method.NonLinearApproximation), 16);
    try testing.expectEqual(@backingInt(tersets.Method.SerfQT), 17);
    try testing.expectEqual(@backingInt(tersets.Method.BitPackedBUFF), 18);
    try testing.expectEqual(@backingInt(tersets.Method.Chimp64), 19);
    try testing.expectEqual(@backingInt(tersets.Method.Chimp128), 20);
    try testing.expectEqual(@backingInt(tersets.Method.BitPackedDeltaEncoding), 21);
    try testing.expectEqual(@backingInt(tersets.Method.DiscreteFourierTransform), 22);
    try testing.expectEqual(@backingInt(tersets.Method.MacaqueS), 23);
    try testing.expectEqual(@backingInt(tersets.Method.MacaqueV), 24);
    try testing.expectEqual(@backingInt(tersets.Method.LargestTriangleThreeBuckets), 25);
    try testing.expectEqual(@backingInt(tersets.Method.Elf), 26);
    try testing.expectEqual(@backingInt(tersets.Method.Camel), 27);
    try testing.expectEqual(@backingInt(tersets.Method.ElfPlus), 28);
    try testing.expectEqual(@backingInt(tersets.Method.Shrink), 29);
    try testing.expectEqual(@backingInt(tersets.Method.Gorilla), 30);
    try testing.expectEqual(@backingInt(tersets.Method.SerfXOR), 31);
}

test "error for unknown compression method" {
    const uncompressed_values = UncompressedValues{
        .data = undefined,
        .len = undefined,
    };
    var compressed_values = CompressedValues{
        .data = undefined,
        .len = undefined,
    };

    const method_index: u8 = math.maxInt(u8);
    const configuration = "{ \"abs_error_bound\": 0.0 }";

    const return_code = compress(
        uncompressed_values,
        &compressed_values,
        method_index,
        configuration,
    );

    try testing.expectEqual(1, return_code);
}

test "empty for empty input when compressing" {
    const uncompressed_values = UncompressedValues{
        .data = undefined,
        .len = 0,
    };
    var compressed_values = CompressedValues{
        .data = undefined,
        .len = undefined,
    };

    const method_index: u8 = 0;
    const configuration = "{ \"abs_error_bound\": 0.1 }";

    const return_code = compress(
        uncompressed_values,
        &compressed_values,
        method_index,
        configuration,
    );

    try testing.expectEqual(0, return_code);
    try testing.expectEqual(0, compressed_values.len);
}

test "error for negative error bound when compressing" {
    const uncompressed_array = [_]f64{ 0.1, 0.3, 0.4, 0.5 };
    const uncompressed_values = UncompressedValues{
        .data = &uncompressed_array,
        .len = uncompressed_array.len,
    };
    var compressed_values = CompressedValues{ .data = undefined, .len = undefined };

    const method_index: u8 = @backingInt(tersets.Method.PoorMansCompressionMidrange);
    const configuration = "{ \"abs_error_bound\": -1.0 }";

    const return_code = compress(
        uncompressed_values,
        &compressed_values,
        method_index,
        configuration,
    );
    try testing.expectEqual(3, return_code);
}

test "error for unknown decompression method" {
    var single_element_array: [1]u8 = [_]u8{255};

    const compressed_values = CompressedValues{ .data = &single_element_array, .len = 1 };
    var decompressed_values = UncompressedValues{ .data = undefined, .len = undefined };

    const return_code = decompress(compressed_values, &decompressed_values);

    try testing.expectEqual(1, return_code);
}

test "empty for empty input when decompressing" {
    const compressed_values = CompressedValues{ .data = undefined, .len = 0 };
    var decompressed_values = UncompressedValues{ .data = undefined, .len = undefined };

    const return_code = decompress(compressed_values, &decompressed_values);

    try testing.expectEqual(0, return_code);
    try testing.expectEqual(0, decompressed_values.len);
}

test "can compress and decompress" {
    const uncompressed_array = [_]f64{ 0.1, 1.1, 1.9, 2.5, 3.8 };
    const uncompressed_values = UncompressedValues{
        .data = &uncompressed_array,
        .len = uncompressed_array.len,
    };
    var compressed_values = CompressedValues{ .data = undefined, .len = undefined };
    var decompressed_values = UncompressedValues{
        .data = &uncompressed_array,
        .len = uncompressed_array.len,
    };
    const method_index: u8 = 0;
    const configuration = "{ \"abs_error_bound\": 0.0 }";

    const compress_return_code = compress(
        uncompressed_values,
        &compressed_values,
        method_index,
        configuration,
    );
    try testing.expectEqual(0, compress_return_code);

    const decompress_return_code = decompress(
        compressed_values,
        &decompressed_values,
    );

    try testing.expectEqual(0, decompress_return_code);
    try testing.expectEqual(uncompressed_values.len, decompressed_values.len);

    var i: usize = 0;
    while (i < decompressed_values.len) : (i += 1) {
        try testing.expectEqual(uncompressed_values.data[i], decompressed_values.data[i]);
    }
}

test "free allocated compressed values" {
    // Allocate a dummy compressed values array.
    const array = try allocator.alloc(u8, 16);

    // Fill to make it less trivial.
    for (array, 0..) |*value, i|
        value.* = @as(u8, @intCast(i));

    var compressed_values = CompressedValues{
        .data = array.ptr,
        .len = array.len,
    };

    // First free should release the array and zero the length.
    freeArray(CompressedValues, &compressed_values);
    try testing.expectEqual(@as(usize, 0), compressed_values.len);

    // Second free should no try to deallocate again.
    freeArray(CompressedValues, &compressed_values);
    try testing.expectEqual(@as(usize, 0), compressed_values.len);
}

test "free allocated uncompressed values" {
    const array = try allocator.alloc(f64, 4);
    for (array, 0..) |*value, i|
        value.* = @as(f64, @floatFromInt(i));

    var uncompressed_values = UncompressedValues{
        .data = array.ptr,
        .len = array.len,
    };

    freeArray(UncompressedValues, &uncompressed_values);
    try testing.expectEqual(@as(usize, 0), uncompressed_values.len);

    freeArray(UncompressedValues, &uncompressed_values);
    try testing.expectEqual(@as(usize, 0), uncompressed_values.len);
}
