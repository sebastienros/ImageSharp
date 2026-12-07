// Copyright (c) Six Labors.
// Licensed under the Six Labors Split License.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SixLabors.ImageSharp.Common.Helpers;

namespace SixLabors.ImageSharp;

/// <content>
/// Contains the hardware-intrinsic byte and floating-point conversion kernels.
/// </content>
internal static partial class SimdUtils
{
    /// <content>
    /// Converts bytes to normalized floats and scaled floats to saturated bytes with explicit vector widths.
    /// </content>
    public static partial class HwIntrinsics
    {
        /// <summary>
        /// Count the number of leading zero bits in a mask.
        /// Similar in behavior to the x86 instruction LZCNT.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <returns>The number of leading zero bits, in the range 0 to 16. The result is 16 when the value is zero.</returns>
        public static ushort LeadingZeroCount(ushort value)
            => (ushort)(BitOperations.LeadingZeroCount(value) - 16);

        /// <summary>
        /// Count the number of trailing zero bits in an integer value.
        /// Similar in behavior to the x86 instruction TZCNT.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <returns>The number of trailing zero bits, in the range 0 to 16. The result is 16 when the value is zero.</returns>
        public static ushort TrailingZeroCount(ushort value)
            => (ushort)(BitOperations.TrailingZeroCount(value << 16) - 16);

        /// <summary>
        /// <see cref="ByteToNormalizedFloat"/> as many elements as possible, slicing them down (keeping the remainder).
        /// </summary>
        /// <param name="source">The source buffer.</param>
        /// <param name="destination">The destination buffer.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public static void ByteToNormalizedFloatReduce(
            ref ReadOnlySpan<byte> source,
            ref Span<float> destination)
            => ByteToNormalizedFloatReduce<PixelFormats.PixelOperations.NoAlphaOperator>(ref source, ref destination);

        /// <summary>
        /// <see cref="ByteToNormalizedFloat{TAlpha}"/> as many elements as possible, slicing them down (keeping the remainder).
        /// </summary>
        /// <typeparam name="TAlpha">The alpha step that the conversion applies before each store.</typeparam>
        /// <param name="source">The source buffer.</param>
        /// <param name="destination">The destination buffer.</param>
        public static void ByteToNormalizedFloatReduce<TAlpha>(
            ref ReadOnlySpan<byte> source,
            ref Span<float> destination)
            where TAlpha : struct, PixelFormats.PixelOperations.IAlphaOperator
        {
            DebugGuard.IsTrue(source.Length == destination.Length, nameof(source), "Input spans must be of same length!");

            if (Vector128.IsHardwareAccelerated)
            {
                // The vector steps convert whole groups of 4 bytes (one RGBA pixel), so only the last 0 to 3 bytes stay for the
                // scalar remainder.
                int adjustedCount = source.Length - Numerics.ModuloP2(source.Length, 4);

                if (adjustedCount > 0)
                {
                    ByteToNormalizedFloat<TAlpha>(source[..adjustedCount], destination[..adjustedCount]);

                    source = source[adjustedCount..];
                    destination = destination[adjustedCount..];
                }
            }
        }

        /// <summary>
        /// Implementation <see cref="SimdUtils.ByteToNormalizedFloat"/>, which is faster on new RyuJIT runtime.
        /// </summary>
        /// <param name="source">The source buffer.</param>
        /// <param name="destination">The destination buffer.</param>
        /// <remarks>
        /// Implementation is based on MagicScaler code:
        /// https://github.com/saucecontrol/PhotoSauce/blob/b5811908041200488aa18fdfd17df5fc457415dc/src/MagicScaler/Magic/Processors/ConvertersFloat.cs#L80-L182
        /// </remarks>
        public static void ByteToNormalizedFloat(
            ReadOnlySpan<byte> source,
            Span<float> destination)
            => ByteToNormalizedFloat<PixelFormats.PixelOperations.NoAlphaOperator>(source, destination);

        /// <summary>
        /// Converts bytes to floats in [0, 1], and applies <typeparamref name="TAlpha"/> to the floats before each store.
        /// </summary>
        /// <remarks>
        /// <para>
        /// The conversion uses the widest accelerated width first. Then it converts the rest with each narrower width, and
        /// the last whole pixels with one 4-byte step each. Thus, a short row or the tail of a row does not use scalar code.
        /// All steps use the same arithmetic, so a byte gives the same float at each width.
        /// </para>
        /// <para>
        /// Each float vector holds whole RGBA groups, because each step converts a multiple of 4 bytes and starts at a multiple of 4.
        /// Thus, an alpha step that reads RGBA groups is valid for RGBA pixel data. Each step loads all of its bytes before it
        /// stores its floats, and the steps move forward. The staging in <c>Rgba32CompatiblePixelOperations{TPixel}.Unpack</c>
        /// puts the bytes at the end of the destination and needs this order.
        /// </para>
        /// </remarks>
        /// <typeparam name="TAlpha">The alpha step that the conversion applies before each store.</typeparam>
        /// <param name="source">The source buffer. Its length is a multiple of 4.</param>
        /// <param name="destination">The destination buffer.</param>
        public static void ByteToNormalizedFloat<TAlpha>(
            ReadOnlySpan<byte> source,
            Span<float> destination)
            where TAlpha : struct, PixelFormats.PixelOperations.IAlphaOperator
        {
            const double reciprocal = 1D / byte.MaxValue;
            const float reciprocalHigh = (float)reciprocal;
            const float reciprocalLow = (float)(reciprocal - reciprocalHigh);

            DebugVerifySpanInput(source, destination, 4);

            nuint length = (uint)source.Length;
            nuint i = 0;
            ref byte sourceBase = ref MemoryMarshal.GetReference(source);
            ref float destinationBase = ref MemoryMarshal.GetReference(destination);

            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> high = Vector512.Create(reciprocalHigh);
                Vector512<float> low = Vector512.Create(reciprocalLow);

                for (; length - i >= (uint)Vector512<byte>.Count; i += (uint)Vector512<byte>.Count)
                {
                    // Each 16-byte group widens to sixteen 32-bit lanes.
                    Vector512<int> i0 = Vector512_.Widen(Vector128.LoadUnsafe(ref sourceBase, i));
                    Vector512<int> i1 = Vector512_.Widen(Vector128.LoadUnsafe(ref sourceBase, i + (nuint)Vector512<int>.Count));
                    Vector512<int> i2 = Vector512_.Widen(Vector128.LoadUnsafe(ref sourceBase, i + (nuint)(Vector512<int>.Count * 2)));
                    Vector512<int> i3 = Vector512_.Widen(Vector128.LoadUnsafe(ref sourceBase, i + (nuint)(Vector512<int>.Count * 3)));

                    Vector512<float> f0 = Vector512.ConvertToSingle(i0);
                    Vector512<float> f1 = Vector512.ConvertToSingle(i1);
                    Vector512<float> f2 = Vector512.ConvertToSingle(i2);
                    Vector512<float> f3 = Vector512.ConvertToSingle(i3);

                    // The residual term restores the correctly rounded byte / 255F result without paying for vector division.
                    f0 = Vector512.FusedMultiplyAdd(f0, high, f0 * low);
                    f1 = Vector512.FusedMultiplyAdd(f1, high, f1 * low);
                    f2 = Vector512.FusedMultiplyAdd(f2, high, f2 * low);
                    f3 = Vector512.FusedMultiplyAdd(f3, high, f3 * low);

                    // The alpha step runs in registers, so an associated conversion needs no second pass.
                    TAlpha.Apply(f0).StoreUnsafe(ref destinationBase, i);
                    TAlpha.Apply(f1).StoreUnsafe(ref destinationBase, i + (nuint)Vector512<float>.Count);
                    TAlpha.Apply(f2).StoreUnsafe(ref destinationBase, i + (nuint)(Vector512<float>.Count * 2));
                    TAlpha.Apply(f3).StoreUnsafe(ref destinationBase, i + (nuint)(Vector512<float>.Count * 3));
                }
            }

            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> high = Vector256.Create(reciprocalHigh);
                Vector256<float> low = Vector256.Create(reciprocalLow);

                // This is the main loop without 512-bit vectors. After the 512-bit steps, it runs at most once.
                for (; length - i >= (uint)Vector256<byte>.Count; i += (uint)Vector256<byte>.Count)
                {
                    // Each 8-byte group widens to eight 32-bit lanes. The 8-byte loads do not read past the source.
                    Vector256<int> i0 = Vector256_.Widen(Vector64.LoadUnsafe(ref sourceBase, i));
                    Vector256<int> i1 = Vector256_.Widen(Vector64.LoadUnsafe(ref sourceBase, i + (nuint)Vector256<int>.Count));
                    Vector256<int> i2 = Vector256_.Widen(Vector64.LoadUnsafe(ref sourceBase, i + (nuint)(Vector256<int>.Count * 2)));
                    Vector256<int> i3 = Vector256_.Widen(Vector64.LoadUnsafe(ref sourceBase, i + (nuint)(Vector256<int>.Count * 3)));

                    Vector256<float> f0 = Vector256.ConvertToSingle(i0);
                    Vector256<float> f1 = Vector256.ConvertToSingle(i1);
                    Vector256<float> f2 = Vector256.ConvertToSingle(i2);
                    Vector256<float> f3 = Vector256.ConvertToSingle(i3);

                    f0 = Vector256.FusedMultiplyAdd(f0, high, f0 * low);
                    f1 = Vector256.FusedMultiplyAdd(f1, high, f1 * low);
                    f2 = Vector256.FusedMultiplyAdd(f2, high, f2 * low);
                    f3 = Vector256.FusedMultiplyAdd(f3, high, f3 * low);

                    TAlpha.Apply(f0).StoreUnsafe(ref destinationBase, i);
                    TAlpha.Apply(f1).StoreUnsafe(ref destinationBase, i + (nuint)Vector256<float>.Count);
                    TAlpha.Apply(f2).StoreUnsafe(ref destinationBase, i + (nuint)(Vector256<float>.Count * 2));
                    TAlpha.Apply(f3).StoreUnsafe(ref destinationBase, i + (nuint)(Vector256<float>.Count * 3));
                }
            }

            if (Vector128.IsHardwareAccelerated)
            {
                Vector128<float> high = Vector128.Create(reciprocalHigh);
                Vector128<float> low = Vector128.Create(reciprocalLow);

                // This is the main loop without 256-bit vectors. After the wider steps, it runs at most once.
                for (; length - i >= (uint)Vector128<byte>.Count; i += (uint)Vector128<byte>.Count)
                {
                    // The 16 bytes widen to four vectors of four 32-bit lanes.
                    Vector128_.Widen(
                        Vector128.LoadUnsafe(ref sourceBase, i),
                        out Vector128<int> i0,
                        out Vector128<int> i1,
                        out Vector128<int> i2,
                        out Vector128<int> i3);

                    Vector128<float> f0 = Vector128.ConvertToSingle(i0);
                    Vector128<float> f1 = Vector128.ConvertToSingle(i1);
                    Vector128<float> f2 = Vector128.ConvertToSingle(i2);
                    Vector128<float> f3 = Vector128.ConvertToSingle(i3);

                    f0 = Vector128.FusedMultiplyAdd(f0, high, f0 * low);
                    f1 = Vector128.FusedMultiplyAdd(f1, high, f1 * low);
                    f2 = Vector128.FusedMultiplyAdd(f2, high, f2 * low);
                    f3 = Vector128.FusedMultiplyAdd(f3, high, f3 * low);

                    TAlpha.Apply(f0).StoreUnsafe(ref destinationBase, i);
                    TAlpha.Apply(f1).StoreUnsafe(ref destinationBase, i + (nuint)Vector128<float>.Count);
                    TAlpha.Apply(f2).StoreUnsafe(ref destinationBase, i + (nuint)(Vector128<float>.Count * 2));
                    TAlpha.Apply(f3).StoreUnsafe(ref destinationBase, i + (nuint)(Vector128<float>.Count * 3));
                }

                // The last 1 to 3 whole pixels. The length is a multiple of 4, so each step reads 4 bytes of the source.
                for (; i < length; i += 4)
                {
                    // The 4 bytes go into the low lane, and two widens give four 32-bit lanes. The values are less than 256,
                    // so the signed conversion is exact.
                    Vector128<byte> bytes = Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref sourceBase, i))).AsByte();
                    Vector128<float> f = Vector128.ConvertToSingle(Vector128.WidenLower(Vector128.WidenLower(bytes)).AsInt32());
                    TAlpha.Apply(Vector128.FusedMultiplyAdd(f, high, f * low)).StoreUnsafe(ref destinationBase, i);
                }
            }
        }

        /// <summary>
        /// <see cref="NormalizedFloatToByteSaturate"/> as many elements as possible, slicing them down (keeping the remainder).
        /// </summary>
        /// <param name="source">The source buffer.</param>
        /// <param name="destination">The destination buffer.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public static void NormalizedFloatToByteSaturateReduce(
            ref ReadOnlySpan<float> source,
            ref Span<byte> destination)
            => FloatToByteSaturateReduce(ref source, ref destination, byte.MaxValue);

        /// <summary>
        /// Converts as many scaled floating-point values as possible to bytes and retains the unconverted remainder.
        /// </summary>
        /// <param name="source">The source buffer.</param>
        /// <param name="destination">The destination buffer.</param>
        /// <param name="scaleFactor">The factor applied before conversion.</param>
        [MethodImpl(InliningOptions.ShortMethod)]
        public static void FloatToByteSaturateReduce(
            ref ReadOnlySpan<float> source,
            ref Span<byte> destination,
            float scaleFactor)
            => FloatToByteSaturateReduce<PixelFormats.PixelOperations.NoAlphaOperator>(ref source, ref destination, scaleFactor);

        /// <summary>
        /// Converts as many scaled floating-point values as possible to bytes with <see cref="FloatToByteSaturate{TAlpha}"/>,
        /// and retains the unconverted remainder.
        /// </summary>
        /// <typeparam name="TAlpha">The alpha step that the conversion applies before the scale.</typeparam>
        /// <param name="source">The source buffer.</param>
        /// <param name="destination">The destination buffer.</param>
        /// <param name="scaleFactor">The factor applied before conversion.</param>
        public static void FloatToByteSaturateReduce<TAlpha>(
            ref ReadOnlySpan<float> source,
            ref Span<byte> destination,
            float scaleFactor)
            where TAlpha : struct, PixelFormats.PixelOperations.IAlphaOperator
        {
            DebugGuard.IsTrue(source.Length == destination.Length, nameof(source), "Input spans must be of same length!");

            if (Vector128.IsHardwareAccelerated)
            {
                // The vector steps convert whole groups of 4 floats (one RGBA pixel), so only the last 0 to 3 floats stay for the
                // scalar remainder.
                int adjustedCount = source.Length - Numerics.ModuloP2(source.Length, 4);

                if (adjustedCount > 0)
                {
                    FloatToByteSaturate<TAlpha>(
                        source[..adjustedCount],
                        destination[..adjustedCount],
                        scaleFactor);

                    source = source[adjustedCount..];
                    destination = destination[adjustedCount..];
                }
            }
        }

        /// <summary>
        /// Implementation of <see cref="SimdUtils.NormalizedFloatToByteSaturate"/>, which is faster on new .NET runtime.
        /// </summary>
        /// <param name="source">The source buffer.</param>
        /// <param name="destination">The destination buffer.</param>
        /// <remarks>
        /// Implementation is based on MagicScaler code:
        /// https://github.com/saucecontrol/PhotoSauce/blob/b5811908041200488aa18fdfd17df5fc457415dc/src/MagicScaler/Magic/Processors/ConvertersFloat.cs#L541-L622
        /// </remarks>
        public static void NormalizedFloatToByteSaturate(
            ReadOnlySpan<float> source,
            Span<byte> destination)
            => FloatToByteSaturate(source, destination, byte.MaxValue);

        /// <summary>
        /// Converts scaled floating-point values to bytes.
        /// Each byte is the scaled value rounded to the nearest integer, with ties to even, and saturated to [0, 255].
        /// </summary>
        /// <param name="source">The source buffer. Its length is a multiple of 4.</param>
        /// <param name="destination">The destination buffer.</param>
        /// <param name="scaleFactor">The factor applied before conversion.</param>
        public static void FloatToByteSaturate(
            ReadOnlySpan<float> source,
            Span<byte> destination,
            float scaleFactor)
            => FloatToByteSaturate<PixelFormats.PixelOperations.NoAlphaOperator>(source, destination, scaleFactor);

        /// <summary>
        /// Converts scaled floating-point values to bytes, and applies <typeparamref name="TAlpha"/> to the floats before the
        /// scale. Each byte is the scaled value rounded to the nearest integer, with ties to even, and saturated to [0, 255].
        /// </summary>
        /// <remarks>
        /// <para>
        /// The conversion uses the widest accelerated width first. Then it converts the rest with each narrower width, and
        /// the last whole pixels with one 4-float step each. Thus, a short row or the tail of a row does not use scalar code.
        /// All steps round to even and narrow with saturation, as the vector overloads of <c>FloatToByteSaturate</c> do, so a float
        /// gives the same byte at each width.
        /// </para>
        /// <para>
        /// Each float vector holds whole RGBA groups, because each step converts a multiple of 4 floats and starts at a multiple
        /// of 4. Thus, an alpha step that reads RGBA groups is valid for RGBA pixel data. Each step loads all of its floats
        /// before it stores its bytes, and the steps move forward. The three-byte formats of
        /// <c>Rgba32CompatiblePixelOperations{TPixel}.Pack</c> write the bytes at the start of the source and need this order.
        /// </para>
        /// </remarks>
        /// <typeparam name="TAlpha">The alpha step that the conversion applies before the scale.</typeparam>
        /// <param name="source">The source buffer. Its length is a multiple of 4.</param>
        /// <param name="destination">The destination buffer.</param>
        /// <param name="scaleFactor">The factor applied before conversion.</param>
        public static void FloatToByteSaturate<TAlpha>(
            ReadOnlySpan<float> source,
            Span<byte> destination,
            float scaleFactor)
            where TAlpha : struct, PixelFormats.PixelOperations.IAlphaOperator
        {
            DebugVerifySpanInput(source, destination, 4);

            nuint length = (uint)source.Length;
            nuint i = 0;
            ref float sourceBase = ref MemoryMarshal.GetReference(source);
            ref byte destinationBase = ref MemoryMarshal.GetReference(destination);

            // The source can hold infinity, NaN, or values outside the int range. The clamp maps NaN to 0 and the
            // other values into [0, 255 / scaleFactor]. Then all values are finite. The vector conversion requires finite values.
            float upperBound = byte.MaxValue / scaleFactor;

            if (Vector512.IsHardwareAccelerated)
            {
                Vector512<float> scale = Vector512.Create(scaleFactor);
                Vector512<float> upper = Vector512.Create(upperBound);

                for (; length - i >= (uint)Vector512<byte>.Count; i += (uint)Vector512<byte>.Count)
                {
                    // Four float vectors give the 64 bytes of one destination vector.
                    Vector512<float> f0 = Vector512.LoadUnsafe(ref sourceBase, i);
                    Vector512<float> f1 = Vector512.LoadUnsafe(ref sourceBase, i + (nuint)Vector512<float>.Count);
                    Vector512<float> f2 = Vector512.LoadUnsafe(ref sourceBase, i + (nuint)(Vector512<float>.Count * 2));
                    Vector512<float> f3 = Vector512.LoadUnsafe(ref sourceBase, i + (nuint)(Vector512<float>.Count * 3));

                    f0 = ColorNumerics.ClampToFinite(TAlpha.Apply(f0), Vector512<float>.Zero, upper);
                    f1 = ColorNumerics.ClampToFinite(TAlpha.Apply(f1), Vector512<float>.Zero, upper);
                    f2 = ColorNumerics.ClampToFinite(TAlpha.Apply(f2), Vector512<float>.Zero, upper);
                    f3 = ColorNumerics.ClampToFinite(TAlpha.Apply(f3), Vector512<float>.Zero, upper);

                    FloatToByteSaturate(f0, f1, f2, f3, scale).StoreUnsafe(ref destinationBase, i);
                }
            }

            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> scale = Vector256.Create(scaleFactor);
                Vector256<float> upper = Vector256.Create(upperBound);

                // This is the main loop without 512-bit vectors. After the 512-bit steps, it runs at most once.
                for (; length - i >= (uint)Vector256<byte>.Count; i += (uint)Vector256<byte>.Count)
                {
                    // Four float vectors give the 32 bytes of one destination vector.
                    Vector256<float> f0 = Vector256.LoadUnsafe(ref sourceBase, i);
                    Vector256<float> f1 = Vector256.LoadUnsafe(ref sourceBase, i + (nuint)Vector256<float>.Count);
                    Vector256<float> f2 = Vector256.LoadUnsafe(ref sourceBase, i + (nuint)(Vector256<float>.Count * 2));
                    Vector256<float> f3 = Vector256.LoadUnsafe(ref sourceBase, i + (nuint)(Vector256<float>.Count * 3));

                    f0 = ColorNumerics.ClampToFinite(TAlpha.Apply(f0), Vector256<float>.Zero, upper);
                    f1 = ColorNumerics.ClampToFinite(TAlpha.Apply(f1), Vector256<float>.Zero, upper);
                    f2 = ColorNumerics.ClampToFinite(TAlpha.Apply(f2), Vector256<float>.Zero, upper);
                    f3 = ColorNumerics.ClampToFinite(TAlpha.Apply(f3), Vector256<float>.Zero, upper);

                    FloatToByteSaturate(f0, f1, f2, f3, scale).StoreUnsafe(ref destinationBase, i);
                }
            }

            if (Vector128.IsHardwareAccelerated)
            {
                Vector128<float> scale = Vector128.Create(scaleFactor);
                Vector128<float> upper = Vector128.Create(upperBound);

                // This is the main loop without 256-bit vectors. After the wider steps, it runs at most once.
                for (; length - i >= (uint)Vector128<byte>.Count; i += (uint)Vector128<byte>.Count)
                {
                    // Four float vectors give the 16 bytes of one destination vector.
                    Vector128<float> f0 = Vector128.LoadUnsafe(ref sourceBase, i);
                    Vector128<float> f1 = Vector128.LoadUnsafe(ref sourceBase, i + (nuint)Vector128<float>.Count);
                    Vector128<float> f2 = Vector128.LoadUnsafe(ref sourceBase, i + (nuint)(Vector128<float>.Count * 2));
                    Vector128<float> f3 = Vector128.LoadUnsafe(ref sourceBase, i + (nuint)(Vector128<float>.Count * 3));

                    f0 = ColorNumerics.ClampToFinite(TAlpha.Apply(f0), Vector128<float>.Zero, upper);
                    f1 = ColorNumerics.ClampToFinite(TAlpha.Apply(f1), Vector128<float>.Zero, upper);
                    f2 = ColorNumerics.ClampToFinite(TAlpha.Apply(f2), Vector128<float>.Zero, upper);
                    f3 = ColorNumerics.ClampToFinite(TAlpha.Apply(f3), Vector128<float>.Zero, upper);

                    FloatToByteSaturate(f0, f1, f2, f3, scale).StoreUnsafe(ref destinationBase, i);
                }

                // The last 1 to 3 whole pixels. The length is a multiple of 4, so each step reads 4 floats of the source.
                for (; i < length; i += 4)
                {
                    // This is the arithmetic of the 16-byte overload for one vector: round to even, then narrow with saturation.
                    // The narrow puts the 4 bytes of the pixel in each 4-byte group, so the low 4 bytes are the pixel.
                    Vector128<float> f = ColorNumerics.ClampToFinite(TAlpha.Apply(Vector128.LoadUnsafe(ref sourceBase, i)), Vector128<float>.Zero, upper);
                    Vector128<int> n = Vector128_.ConvertToInt32RoundToEven(f * scale);
                    uint pixel = Vector128_.NarrowToByteWithSaturation(n, n, n, n).AsUInt32().ToScalar();
                    Unsafe.WriteUnaligned(ref Unsafe.Add(ref destinationBase, i), pixel);
                }
            }
        }

        /// <summary>
        /// Converts four vectors of finite scaled floating-point values to one vector of bytes.
        /// Each byte is the scaled value rounded to the nearest integer, with ties to even, and saturated to [0, 255].
        /// </summary>
        /// <remarks>
        /// Each value must be finite, and each scaled value must be in the <see cref="int"/> range.
        /// The span overload and the JPEG color converters meet this condition. A scaled value outside [0, 255] saturates to 0 or 255.
        /// </remarks>
        /// <param name="f0">The values for bytes 0 to 15.</param>
        /// <param name="f1">The values for bytes 16 to 31.</param>
        /// <param name="f2">The values for bytes 32 to 47.</param>
        /// <param name="f3">The values for bytes 48 to 63.</param>
        /// <param name="scale">The factor applied before conversion.</param>
        /// <returns>The 64 bytes in source order.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<byte> FloatToByteSaturate(
            Vector512<float> f0,
            Vector512<float> f1,
            Vector512<float> f2,
            Vector512<float> f3,
            Vector512<float> scale)
        {
            // Each lane is x * scale rounded to the nearest integer, with ties to even. This is the rule of the scalar
            // remainder in SimdUtils and of the scalar pixel packers, so all widths and platforms give the same bytes.
            // The narrowing saturates negative results to 0 and results above 255 to 255.
            return Vector512_.NarrowToByteWithSaturation(
                Vector512_.ConvertToInt32RoundToEven(f0 * scale),
                Vector512_.ConvertToInt32RoundToEven(f1 * scale),
                Vector512_.ConvertToInt32RoundToEven(f2 * scale),
                Vector512_.ConvertToInt32RoundToEven(f3 * scale));
        }

        /// <summary>
        /// Converts four vectors of finite scaled floating-point values to one vector of bytes.
        /// Each byte is the scaled value rounded to the nearest integer, with ties to even, and saturated to [0, 255].
        /// </summary>
        /// <remarks>
        /// Each value must be finite, and each scaled value must be in the <see cref="int"/> range.
        /// The span overload and the JPEG color converters meet this condition. A scaled value outside [0, 255] saturates to 0 or 255.
        /// </remarks>
        /// <param name="f0">The values for bytes 0 to 7.</param>
        /// <param name="f1">The values for bytes 8 to 15.</param>
        /// <param name="f2">The values for bytes 16 to 23.</param>
        /// <param name="f3">The values for bytes 24 to 31.</param>
        /// <param name="scale">The factor applied before conversion.</param>
        /// <returns>The 32 bytes in source order.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<byte> FloatToByteSaturate(
            Vector256<float> f0,
            Vector256<float> f1,
            Vector256<float> f2,
            Vector256<float> f3,
            Vector256<float> scale)
        {
            // See the Vector512 overload.
            return Vector256_.NarrowToByteWithSaturation(
                Vector256_.ConvertToInt32RoundToEven(f0 * scale),
                Vector256_.ConvertToInt32RoundToEven(f1 * scale),
                Vector256_.ConvertToInt32RoundToEven(f2 * scale),
                Vector256_.ConvertToInt32RoundToEven(f3 * scale));
        }

        /// <summary>
        /// Converts four vectors of finite scaled floating-point values to one vector of bytes.
        /// Each byte is the scaled value rounded to the nearest integer, with ties to even, and saturated to [0, 255].
        /// </summary>
        /// <remarks>
        /// Each value must be finite, and each scaled value must be in the <see cref="int"/> range.
        /// The span overload and the JPEG color converters meet this condition. A scaled value outside [0, 255] saturates to 0 or 255.
        /// </remarks>
        /// <param name="f0">The values for bytes 0 to 3.</param>
        /// <param name="f1">The values for bytes 4 to 7.</param>
        /// <param name="f2">The values for bytes 8 to 11.</param>
        /// <param name="f3">The values for bytes 12 to 15.</param>
        /// <param name="scale">The factor applied before conversion.</param>
        /// <returns>The 16 bytes in source order.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<byte> FloatToByteSaturate(
            Vector128<float> f0,
            Vector128<float> f1,
            Vector128<float> f2,
            Vector128<float> f3,
            Vector128<float> scale)
        {
            // See the Vector512 overload.
            return Vector128_.NarrowToByteWithSaturation(
                Vector128_.ConvertToInt32RoundToEven(f0 * scale),
                Vector128_.ConvertToInt32RoundToEven(f1 * scale),
                Vector128_.ConvertToInt32RoundToEven(f2 * scale),
                Vector128_.ConvertToInt32RoundToEven(f3 * scale));
        }
    }
}
