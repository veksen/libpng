/* filter_sse2_intrinsics.c - SSE2 optimized filter functions
 *
 * Copyright (c) 2018 Cosmin Truta
 * Copyright (c) 2016-2017 Glenn Randers-Pehrson
 * Written by Mike Klein and Matt Sarett
 * Derived from arm/filter_neon_intrinsics.c
 *
 * This code is released under the libpng license.
 * For conditions of distribution and use, see the disclaimer
 * and license in png.h
 */

#include "../pngpriv.h"

#ifdef PNG_READ_SUPPORTED

#if PNG_INTEL_SSE_IMPLEMENTATION > 0

#include <immintrin.h>

/* Functions in this file look at most 3 pixels (a,b,c) to predict the 4th (d).
 * They're positioned like this:
 *    prev:  c b
 *    row:   a d
 * The Sub filter predicts d=a, Avg d=(a+b)/2, and Paeth predicts d to be
 * whichever of a, b, or c is closest to p=a+b-c.
 */

static __m128i
load4(const void *p)
{
   int tmp;
   memcpy(&tmp, p, sizeof(tmp));
   return _mm_cvtsi32_si128(tmp);
}

static void
store4(void *p, __m128i v)
{
   int tmp = _mm_cvtsi128_si32(v);
   memcpy(p, &tmp, sizeof(int));
}

static __m128i
load3(const void *p)
{
   png_uint_32 tmp = 0;
   memcpy(&tmp, p, 3);
   return _mm_cvtsi32_si128(tmp);
}

static void
store3(void *p, __m128i v)
{
   int tmp = _mm_cvtsi128_si32(v);
   memcpy(p, &tmp, 3);
}

void
png_read_filter_row_sub3_sse2(png_row_infop row_info, png_bytep row,
    png_const_bytep prev)
{
   /* The Sub filter predicts each pixel as the previous pixel, a.
    * There is no pixel to the left of the first pixel.  It's encoded directly.
    * That works with our main loop if we just say that left pixel was zero.
    */
   size_t rb;

   __m128i a, d = _mm_setzero_si128();

   png_debug(1, "in png_read_filter_row_sub3_sse2");

   rb = row_info->rowbytes;
   while (rb >= 4) {
      a = d; d = load4(row);
      d = _mm_add_epi8(d, a);
      store3(row, d);

      row += 3;
      rb  -= 3;
   }
   if (rb > 0) {
      a = d; d = load3(row);
      d = _mm_add_epi8(d, a);
      store3(row, d);

      row += 3;
      rb  -= 3;
   }
   PNG_UNUSED(prev)
}

void
png_read_filter_row_sub4_sse2(png_row_infop row_info, png_bytep row,
    png_const_bytep prev)
{
   /* The Sub filter predicts each pixel as the previous pixel, a.
    * There is no pixel to the left of the first pixel.  It's encoded directly.
    * That works with our main loop if we just say that left pixel was zero.
    */
   size_t rb;

   __m128i a, d = _mm_setzero_si128();

   png_debug(1, "in png_read_filter_row_sub4_sse2");

   rb = row_info->rowbytes+4;
   while (rb > 4) {
      a = d; d = load4(row);
      d = _mm_add_epi8(d, a);
      store4(row, d);

      row += 4;
      rb  -= 4;
   }
   PNG_UNUSED(prev)
}

void
png_read_filter_row_avg3_sse2(png_row_infop row_info, png_bytep row,
    png_const_bytep prev)
{
   /* The Avg filter predicts each pixel as the (truncated) average of a and b.
    * There's no pixel to the left of the first pixel.  Luckily, it's
    * predicted to be half of the pixel above it.  So again, this works
    * perfectly with our loop if we make sure a starts at zero.
    */

   size_t rb;

   const __m128i zero = _mm_setzero_si128();

   __m128i b;
   __m128i a, d = zero;

   png_debug(1, "in png_read_filter_row_avg3_sse2");
   rb = row_info->rowbytes;
   while (rb >= 4) {
      __m128i avg;
             b = load4(prev);
      a = d; d = load4(row );

      /* PNG requires a truncating average, so we can't just use _mm_avg_epu8 */
      avg = _mm_avg_epu8(a,b);
      /* ...but we can fix it up by subtracting off 1 if it rounded up. */
      avg = _mm_sub_epi8(avg, _mm_and_si128(_mm_xor_si128(a,b),
                                            _mm_set1_epi8(1)));
      d = _mm_add_epi8(d, avg);
      store3(row, d);

      prev += 3;
      row  += 3;
      rb   -= 3;
   }
   if (rb > 0) {
      __m128i avg;
             b = load3(prev);
      a = d; d = load3(row );

      /* PNG requires a truncating average, so we can't just use _mm_avg_epu8 */
      avg = _mm_avg_epu8(a,b);
      /* ...but we can fix it up by subtracting off 1 if it rounded up. */
      avg = _mm_sub_epi8(avg, _mm_and_si128(_mm_xor_si128(a,b),
                                            _mm_set1_epi8(1)));

      d = _mm_add_epi8(d, avg);
      store3(row, d);

      prev += 3;
      row  += 3;
      rb   -= 3;
   }
}

void
png_read_filter_row_avg4_sse2(png_row_infop row_info, png_bytep row,
    png_const_bytep prev)
{
   /* The Avg filter predicts each pixel as the (truncated) average of a and b.
    * There's no pixel to the left of the first pixel.  Luckily, it's
    * predicted to be half of the pixel above it.  So again, this works
    * perfectly with our loop if we make sure a starts at zero.
    */
   size_t rb;
   const __m128i zero = _mm_setzero_si128();
   __m128i b;
   __m128i a, d = zero;

   png_debug(1, "in png_read_filter_row_avg4_sse2");

   rb = row_info->rowbytes+4;
   while (rb > 4) {
      __m128i avg;
             b = load4(prev);
      a = d; d = load4(row );

      /* PNG requires a truncating average, so we can't just use _mm_avg_epu8 */
      avg = _mm_avg_epu8(a,b);
      /* ...but we can fix it up by subtracting off 1 if it rounded up. */
      avg = _mm_sub_epi8(avg, _mm_and_si128(_mm_xor_si128(a,b),
                                            _mm_set1_epi8(1)));

      d = _mm_add_epi8(d, avg);
      store4(row, d);

      prev += 4;
      row  += 4;
      rb   -= 4;
   }
}

/* Returns |x| for 16-bit lanes. */
static __m128i
abs_i16(__m128i x)
{
#if PNG_INTEL_SSE_IMPLEMENTATION >= 2
   return _mm_abs_epi16(x);
#else
   /* Read this all as, return x<0 ? -x : x.
   * To negate two's complement, you flip all the bits then add 1.
    */
   __m128i is_negative = _mm_cmplt_epi16(x, _mm_setzero_si128());

   /* Flip negative lanes. */
   x = _mm_xor_si128(x, is_negative);

   /* +1 to negative lanes, else +0. */
   x = _mm_sub_epi16(x, is_negative);
   return x;
#endif
}

/* Bytewise c ? t : e. */
static __m128i
if_then_else(__m128i c, __m128i t, __m128i e)
{
#if PNG_INTEL_SSE_IMPLEMENTATION >= 3
   return _mm_blendv_epi8(e,t,c);
#else
   return _mm_or_si128(_mm_and_si128(c, t), _mm_andnot_si128(c, e));
#endif
}

void
png_read_filter_row_paeth3_sse2(png_row_infop row_info, png_bytep row,
    png_const_bytep prev)
{
   /* Paeth tries to predict pixel d using the pixel to the left of it, a,
    * and two pixels from the previous row, b and c:
    *   prev: c b
    *   row:  a d
    * The Paeth function predicts d to be whichever of a, b, or c is nearest to
    * p=a+b-c.
    *
    * The first pixel has no left context, and so uses an Up filter, p = b.
    * This works naturally with our main loop's p = a+b-c if we force a and c
    * to zero.
    * Here we zero b and d, which become c and a respectively at the start of
    * the loop.
    */
   size_t rb;
   const __m128i zero = _mm_setzero_si128();
   __m128i c, b = zero,
           a, d = zero;

   png_debug(1, "in png_read_filter_row_paeth3_sse2");

   rb = row_info->rowbytes;
   while (rb >= 4) {
      /* It's easiest to do this math (particularly, deal with pc) with 16-bit
       * intermediates.
       */
      __m128i pa,pb,pc,smallest,nearest;
      c = b; b = _mm_unpacklo_epi8(load4(prev), zero);
      a = d; d = _mm_unpacklo_epi8(load4(row ), zero);

      /* (p-a) == (a+b-c - a) == (b-c) */

      pa = _mm_sub_epi16(b,c);

      /* (p-b) == (a+b-c - b) == (a-c) */
      pb = _mm_sub_epi16(a,c);

      /* (p-c) == (a+b-c - c) == (a+b-c-c) == (b-c)+(a-c) */
      pc = _mm_add_epi16(pa,pb);

      pa = abs_i16(pa);  /* |p-a| */
      pb = abs_i16(pb);  /* |p-b| */
      pc = abs_i16(pc);  /* |p-c| */

      smallest = _mm_min_epi16(pc, _mm_min_epi16(pa, pb));

      /* Paeth breaks ties favoring a over b over c. */
      nearest  = if_then_else(_mm_cmpeq_epi16(smallest, pa), a,
                 if_then_else(_mm_cmpeq_epi16(smallest, pb), b,
                                                             c));

      /* Note `_epi8`: we need addition to wrap modulo 255. */
      d = _mm_add_epi8(d, nearest);
      store3(row, _mm_packus_epi16(d,d));

      prev += 3;
      row  += 3;
      rb   -= 3;
   }
   if (rb > 0) {
      /* It's easiest to do this math (particularly, deal with pc) with 16-bit
       * intermediates.
       */
      __m128i pa,pb,pc,smallest,nearest;
      c = b; b = _mm_unpacklo_epi8(load3(prev), zero);
      a = d; d = _mm_unpacklo_epi8(load3(row ), zero);

      /* (p-a) == (a+b-c - a) == (b-c) */
      pa = _mm_sub_epi16(b,c);

      /* (p-b) == (a+b-c - b) == (a-c) */
      pb = _mm_sub_epi16(a,c);

      /* (p-c) == (a+b-c - c) == (a+b-c-c) == (b-c)+(a-c) */
      pc = _mm_add_epi16(pa,pb);

      pa = abs_i16(pa);  /* |p-a| */
      pb = abs_i16(pb);  /* |p-b| */
      pc = abs_i16(pc);  /* |p-c| */

      smallest = _mm_min_epi16(pc, _mm_min_epi16(pa, pb));

      /* Paeth breaks ties favoring a over b over c. */
      nearest  = if_then_else(_mm_cmpeq_epi16(smallest, pa), a,
                         if_then_else(_mm_cmpeq_epi16(smallest, pb), b,
                                                                     c));

      /* Note `_epi8`: we need addition to wrap modulo 255. */
      d = _mm_add_epi8(d, nearest);
      store3(row, _mm_packus_epi16(d,d));

      prev += 3;
      row  += 3;
      rb   -= 3;
   }
}

void
png_read_filter_row_paeth4_sse2(png_row_infop row_info, png_bytep row,
    png_const_bytep prev)
{
   /* Paeth tries to predict pixel d using the pixel to the left of it, a,
    * and two pixels from the previous row, b and c:
    *   prev: c b
    *   row:  a d
    * The Paeth function predicts d to be whichever of a, b, or c is nearest to
    * p=a+b-c.
    *
    * The first pixel has no left context, and so uses an Up filter, p = b.
    * This works naturally with our main loop's p = a+b-c if we force a and c
    * to zero.
    * Here we zero b and d, which become c and a respectively at the start of
    * the loop.
    */
   size_t rb;
   const __m128i zero = _mm_setzero_si128();
   __m128i pa,pb,pc,smallest,nearest;
   __m128i c, b = zero,
           a, d = zero;

   png_debug(1, "in png_read_filter_row_paeth4_sse2");

   rb = row_info->rowbytes+4;
   while (rb > 4) {
      /* It's easiest to do this math (particularly, deal with pc) with 16-bit
       * intermediates.
       */
      c = b; b = _mm_unpacklo_epi8(load4(prev), zero);
      a = d; d = _mm_unpacklo_epi8(load4(row ), zero);

      /* (p-a) == (a+b-c - a) == (b-c) */
      pa = _mm_sub_epi16(b,c);

      /* (p-b) == (a+b-c - b) == (a-c) */
      pb = _mm_sub_epi16(a,c);

      /* (p-c) == (a+b-c - c) == (a+b-c-c) == (b-c)+(a-c) */
      pc = _mm_add_epi16(pa,pb);

      pa = abs_i16(pa);  /* |p-a| */
      pb = abs_i16(pb);  /* |p-b| */
      pc = abs_i16(pc);  /* |p-c| */

      smallest = _mm_min_epi16(pc, _mm_min_epi16(pa, pb));

      /* Paeth breaks ties favoring a over b over c. */
      nearest  = if_then_else(_mm_cmpeq_epi16(smallest, pa), a,
                         if_then_else(_mm_cmpeq_epi16(smallest, pb), b,
                                                                     c));

      /* Note `_epi8`: we need addition to wrap modulo 255. */
      d = _mm_add_epi8(d, nearest);
      store4(row, _mm_packus_epi16(d,d));

      prev += 4;
      row  += 4;
      rb   -= 4;
   }
}

#endif /* PNG_INTEL_SSE_IMPLEMENTATION > 0 */
#endif /* READ */

#ifdef PNG_WRITE_FILTER_SUPPORTED
#if PNG_INTEL_SSE_IMPLEMENTATION > 0

#include <immintrin.h>

/* Unlike the read filters, where each pixel depends on the one before it, the
 * write filters only look at bytes that are already there, so sixteen bytes can
 * be filtered at a time whatever the size of a pixel.  In what follows a is the
 * byte to the left, b the byte above and c the byte above a.
 */

/* (a + b) / 2, rounded down; pavgb rounds up. */
static __m128i
average_u8(__m128i a, __m128i b)
{
   return _mm_sub_epi8(_mm_avg_epu8(a, b),
       _mm_and_si128(_mm_xor_si128(a, b), _mm_set1_epi8(1)));
}

/* Bytewise c ? t : e. */
static __m128i
select_u8(__m128i c, __m128i t, __m128i e)
{
#if PNG_INTEL_SSE_IMPLEMENTATION >= 3
   return _mm_blendv_epi8(e, t, c);
#else
   return _mm_or_si128(_mm_and_si128(c, t), _mm_andnot_si128(c, e));
#endif
}

/* Whichever of a, b and c is nearest to p = a+b-c, ties going to a, then to b,
 * then to c.
 *
 * With lo and hi the smaller and the larger of a and b, |p-hi| == |c-lo| and
 * |p-lo| == |hi-c|.  If c is between lo and hi then |p-c| is the difference of
 * those two distances.  If it is not then p is beyond lo or hi on the other side,
 * so that one is the nearest; the subtraction below that would be negative gives
 * 0 and selects it.
 *
 * It does not matter which of lo and hi is a: if they are equally far from p
 * then either p == c, which selects c, or a == b, and so lo == hi.
 */
static __m128i
paeth_u8(__m128i a, __m128i b, __m128i c)
{
   __m128i lo = _mm_min_epu8(a, b), hi = _mm_max_epu8(a, b);
   __m128i phi = _mm_subs_epu8(c, lo), plo = _mm_subs_epu8(hi, c);
   __m128i smallest = _mm_min_epu8(phi, plo);
   __m128i pc = _mm_sub_epi8(_mm_max_epu8(phi, plo), smallest);
   __m128i use_hi = _mm_cmpeq_epi8(smallest, phi);
   __m128i not_c = _mm_cmpeq_epi8(_mm_min_epu8(smallest, pc), smallest);

   return select_u8(not_c, select_u8(use_hi, hi, lo), c);
}

/* Both halves of a sum. */
static size_t
total(__m128i sum)
{
   size_t result;

   /* The caller has checked that the total fits in a size_t. */
   sum = _mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum));
   memcpy(&result, &sum, sizeof result);
   return result;
}

/* Return the filter in 'filters' (a set of PNG_FILTER_ flags) that has the
 * smallest sum of distances from zero, the first of them if there is a tie.
 */
static unsigned int
select_filter(png_const_bytep row, png_const_bytep prev, size_t row_bytes,
    size_t bpp, unsigned int filters)
{
   /* The last n bytes of sixteen: loaded from last_bytes+n. */
   static const png_byte last_bytes[32] = {
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      255, 255, 255, 255, 255, 255, 255, 255,
      255, 255, 255, 255, 255, 255, 255, 255
   };
   __m128i none_sum = _mm_setzero_si128();
   __m128i sub_sum = none_sum, up_sum = none_sum;
   __m128i avg_sum = none_sum, paeth_sum = none_sum;
   size_t sums[5], mins = PNG_SIZE_MAX - 256; /* as png_write_find_filter */
   size_t i;
   unsigned int filter, best = PNG_FILTER_NONE;
   int use_prev =
      (filters & (PNG_FILTER_UP | PNG_FILTER_AVG | PNG_FILTER_PAETH)) != 0;
   int use_both = (filters & (PNG_FILTER_AVG | PNG_FILTER_PAETH)) != 0;

   memset(sums, 0, sizeof sums);

   /* The first pixel has nothing to its left. */
   for (i = 0; i < bpp; i++)
   {
      unsigned int b = use_prev ? prev[i] : 0;
      unsigned int none = row[i];
      unsigned int up = (none - b) & 0xff;
      unsigned int avg = (none - b / 2) & 0xff;

      sums[0] += (none < 128) ? none : 256 - none;
      sums[2] += (up < 128) ? up : 256 - up;
      sums[3] += (avg < 128) ? avg : 256 - avg;
   }

   sums[1] = sums[0];
   sums[4] = sums[2];

   /* From here on everything is 128 higher, modulo 256.  That makes the distance
    * of a signed byte from zero the distance of an unsigned one from 128, which
    * psadbw finds and adds up in one go.
    */
   while (i < row_bytes)
   {
      size_t left = row_bytes - i;
      __m128i bias = _mm_set1_epi8(-128);
      __m128i none, sub, up, avg, paeth;

      /* Read the end of the row again rather than go past it. */
      if (left < 16)
         i = row_bytes - 16;

      none = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(row + i)), bias);
      sub = _mm_loadu_si128((const __m128i*)(row + i - bpp));
      up = avg = paeth = bias;

      if (use_prev)
      {
         __m128i b = _mm_loadu_si128((const __m128i*)(prev + i));

         if (use_both)
         {
            __m128i c = _mm_loadu_si128((const __m128i*)(prev + i - bpp));

            avg = _mm_sub_epi8(none, average_u8(sub, b));
            paeth = _mm_sub_epi8(none, paeth_u8(sub, b, c));
         }

         up = _mm_sub_epi8(none, b);
      }

      sub = _mm_sub_epi8(none, sub);

      /* What has been read twice must be counted once. */
      if (left < 16)
      {
         __m128i mask = _mm_loadu_si128((const __m128i*)(last_bytes + left));

         none = _mm_and_si128(none, mask);
         sub = _mm_and_si128(sub, mask);
         up = _mm_and_si128(up, mask);
         avg = _mm_and_si128(avg, mask);
         paeth = _mm_and_si128(paeth, mask);
         bias = _mm_and_si128(bias, mask);
      }

      none_sum = _mm_add_epi64(none_sum, _mm_sad_epu8(none, bias));
      sub_sum = _mm_add_epi64(sub_sum, _mm_sad_epu8(sub, bias));

      if (use_prev)
         up_sum = _mm_add_epi64(up_sum, _mm_sad_epu8(up, bias));

      if (use_both)
      {
         avg_sum = _mm_add_epi64(avg_sum, _mm_sad_epu8(avg, bias));
         paeth_sum = _mm_add_epi64(paeth_sum, _mm_sad_epu8(paeth, bias));
      }

      i += 16;
   }

   sums[0] += total(none_sum);
   sums[1] += total(sub_sum);
   sums[2] += total(up_sum);
   sums[3] += total(avg_sum);
   sums[4] += total(paeth_sum);

   for (i = 0, filter = PNG_FILTER_NONE; i < 5; i++, filter <<= 1)
   {
      if ((filters & filter) != 0 && sums[i] < mins)
      {
         mins = sums[i];
         best = filter;
      }
   }

   return best;
}

png_bytep
png_write_filter_row_sse2(png_bytep row, png_const_bytep prev, png_bytep out,
    size_t row_bytes, unsigned int bpp, unsigned int filters)
{
   size_t i;

   png_debug(1, "in png_write_filter_row_sse2");

   filters &= PNG_ALL_FILTERS;

   /* Step over the filter bytes; all that follows is about the pixels. */
   row++;
   if (prev != NULL)
      prev++;

   /* If there is only one filter then there is nothing to choose. */
   if ((filters & (filters - 1)) != 0)
      filters = select_filter(row, prev, row_bytes, bpp, filters);

   switch (filters)
   {
      case PNG_FILTER_SUB:   *out++ = PNG_FILTER_VALUE_SUB; break;
      case PNG_FILTER_UP:    *out++ = PNG_FILTER_VALUE_UP; break;
      case PNG_FILTER_AVG:   *out++ = PNG_FILTER_VALUE_AVG; break;
      case PNG_FILTER_PAETH: *out++ = PNG_FILTER_VALUE_PAETH; break;
      default:               return row - 1;
   }

   for (i = 0; i < bpp; i++)
   {
      unsigned int b = filters == PNG_FILTER_SUB ? 0 : prev[i];

      out[i] = (png_byte)((row[i] - (filters == PNG_FILTER_AVG ? b / 2 : b)) &
          0xff);
   }

   for (; i < row_bytes; i += 16)
   {
      __m128i predicted;

      /* Write some of the last bytes twice rather than go past the end. */
      if (row_bytes - i < 16)
         i = row_bytes - 16;

      if (filters == PNG_FILTER_UP)
         predicted = _mm_loadu_si128((const __m128i*)(prev + i));

      else
      {
         predicted = _mm_loadu_si128((const __m128i*)(row + i - bpp));

         if (filters != PNG_FILTER_SUB)
         {
            __m128i b = _mm_loadu_si128((const __m128i*)(prev + i));

            if (filters == PNG_FILTER_AVG)
               predicted = average_u8(predicted, b);

            else
               predicted = paeth_u8(predicted, b,
                   _mm_loadu_si128((const __m128i*)(prev + i - bpp)));
         }
      }

      _mm_storeu_si128((__m128i*)(out + i), _mm_sub_epi8(
          _mm_loadu_si128((const __m128i*)(row + i)), predicted));
   }

   return out - 1;
}

#endif /* PNG_INTEL_SSE_IMPLEMENTATION > 0 */
#endif /* WRITE_FILTER */
