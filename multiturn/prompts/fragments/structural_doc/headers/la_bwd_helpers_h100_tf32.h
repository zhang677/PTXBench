#include <cstdint>

/*
tf32 floating point type
wgmma.mma_async.sync.aligned.shape.dtype.tf32.tf32  d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b;
wgmma.mma_async.sync.aligned.shape.dtype.tf32.tf32  d, a, b-desc, scale-d, imm-scale-a, imm-scale-b;
.shape   = {.m64n{N}k8 where N={8, 16, 32, ..., 256}};
.dtype  = {.f32};
*/

__device__ __forceinline__ void wgmma_m64n32k8_tf32_rs_fn_(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint64_t b) {
  // a0-a3 contain raw FP32 bit patterns, constructed with
  // __float_as_uint(value).  Do not pre-round them with cvt.rna.tf32.f32 or
  // __float_to_tf32: the TF32 WGMMA instruction performs its own truncation.
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k8.f32.tf32.tf32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
      "{%16,%17,%18,%19},%20,p,1,1;\n}"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
        "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
        "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
}
