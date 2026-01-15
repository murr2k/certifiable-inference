# Theory of Operation

**Certifiable Inference Engine - Technical Deep Dive**

This document explains how the Certifiable Inference Engine achieves bit-perfect, deterministic neural network inference suitable for safety-critical systems.

---

## 1. The Determinism Problem

Standard machine learning frameworks (PyTorch, TensorFlow, ONNX Runtime) produce non-deterministic results due to:

| Source | Cause | Impact |
|--------|-------|--------|
| **IEEE-754 Floating Point** | Rounding varies by platform, compiler flags, and instruction ordering | Same model produces different outputs on x86 vs ARM |
| **SIMD Reordering** | Parallel operations execute in undefined order | Results depend on CPU microarchitecture |
| **Hash Table Iteration** | Memory-address-based ordering | Configuration traversal order is unpredictable |
| **Dynamic Allocation** | Heap fragmentation affects memory layout | Behavior varies with allocation history |

For safety-critical systems requiring certification (DO-178C, ISO 26262, IEC 62304), this non-determinism is unacceptable. Certification demands:

- **Reproducibility**: Same input always produces same output
- **Traceability**: Every behavior maps to requirements
- **Bounded Resources**: Predictable memory and time usage

---

## 2. The Solution: Fixed-Point Arithmetic

### 2.1 Q16.16 Number Format

Instead of IEEE-754 floating-point, this engine uses Q16.16 fixed-point:

```
┌────────────────────────────────────────────────────────────────┐
│  31  30  ...  16 │ 15  14  ...  1   0                         │
│    Integer Part   │   Fractional Part                          │
│    (16 bits)      │   (16 bits)                                │
└────────────────────────────────────────────────────────────────┘
```

**Properties:**
- **Range**: -32,768.0 to +32,767.99998
- **Precision**: 1/65,536 = 0.0000152588
- **Storage**: 32-bit signed integer (`int32_t`)

**Why This Works:**
- Integer operations are deterministic across all platforms
- No rounding mode ambiguity (shift operations are exact)
- No denormalized numbers, NaN, or infinity edge cases
- Identical results on x86, ARM, RISC-V, MIPS

### 2.2 Arithmetic Operations

**Addition/Subtraction**: Direct integer operations
```c
fixed_t result = a + b;  // Exact, no rounding
```

**Multiplication**: Uses 64-bit intermediate to prevent overflow
```c
fixed_t fixed_mul(fixed_t a, fixed_t b) {
    int64_t temp = (int64_t)a * (int64_t)b;
    temp += FIXED_HALF;  // Round to nearest
    return (fixed_t)(temp >> FIXED_SHIFT);
}
```

**Division**: Pre-shifts dividend to maintain precision
```c
fixed_t fixed_div(fixed_t a, fixed_t b) {
    if (b == 0) return 0;  // Safe failure mode
    int64_t temp = (int64_t)a << FIXED_SHIFT;
    return (fixed_t)(temp / b);
}
```

### 2.3 Quantization Error Management

The 16-bit fractional precision introduces quantization error. Mitigation strategies:

1. **Round-to-nearest**: Adding `FIXED_HALF` before right-shift reduces bias
2. **64-bit accumulators**: Matrix operations accumulate in 64-bit before converting
3. **Range-aware model design**: Neural network weights trained within Q16.16 range

---

## 3. System Architecture

### 3.1 Component Hierarchy

```
┌─────────────────────────────────────────────────────────────────┐
│                    APPLICATION LAYER                            │
│         (Neural Network Models, Image Processing)               │
├─────────────────────────────────────────────────────────────────┤
│                    INFERENCE LAYER                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │ Convolution │  │   Pooling   │  │   Dense Layers          │ │
│  │ (conv2d)    │  │ (maxpool)   │  │   (matmul + bias)       │ │
│  └──────┬──────┘  └──────┬──────┘  └───────────┬─────────────┘ │
│         │                │                     │                │
│         └────────────────┼─────────────────────┘                │
│                          │                                      │
├──────────────────────────┼──────────────────────────────────────┤
│                    MATH LAYER                                   │
│  ┌─────────────┐  ┌──────┴──────┐  ┌─────────────────────────┐ │
│  │   Matrix    │  │ Activations │  │   Deterministic Hash    │ │
│  │ Operations  │  │ (ReLU, etc) │  │   (model metadata)      │ │
│  └──────┬──────┘  └─────────────┘  └─────────────────────────┘ │
│         │                                                       │
├─────────┼───────────────────────────────────────────────────────┤
│         │          FOUNDATION LAYER                             │
│  ┌──────┴──────────────────────────────────────────────────┐   │
│  │              Q16.16 Fixed-Point Arithmetic               │   │
│  │     fixed_mul() | fixed_div() | fixed_add/sub()          │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Data Flow: Dense Neural Network

A typical dense layer computes: `y = activation(W × x + b)`

```
     Input Vector (x)
          │
          ▼
    ┌─────────────┐
    │   GEMM      │  Matrix multiply: W × x
    │ (64-bit acc)│  Uses fx_matrix_mul()
    └─────┬───────┘
          │
          ▼
    ┌─────────────┐
    │  Bias Add   │  Element-wise: + b
    │             │  Uses fx_matrix_add_bias()
    └─────┬───────┘
          │
          ▼
    ┌─────────────┐
    │ Activation  │  Non-linearity: ReLU(x)
    │             │  Uses fx_relu()
    └─────┬───────┘
          │
          ▼
     Output Vector (y)
```

### 3.3 Data Flow: Convolutional Neural Network

A CNN layer pipeline: `Conv2D → ReLU → MaxPool`

```
   Input Feature Map (H × W)
          │
          ▼
    ┌─────────────┐
    │   Conv2D    │  Sliding window dot product
    │  (valid)    │  Output: (H-KH+1) × (W-KW+1)
    └─────┬───────┘
          │
          ▼
    ┌─────────────┐
    │    ReLU     │  max(0, x) element-wise
    │             │
    └─────┬───────┘
          │
          ▼
    ┌─────────────┐
    │  MaxPool    │  2×2 windows, stride 2
    │   2×2       │  Output: H/2 × W/2
    └─────┬───────┘
          │
          ▼
   Output Feature Map
```

---

## 4. Memory Management

### 4.1 Zero Dynamic Allocation

All memory is pre-allocated by the caller. The engine never calls `malloc()` or `free()`.

```c
// Application provides all buffers
fixed_t input_buf[256];     // 16×16 input
fixed_t kernel_buf[9];      // 3×3 kernel
fixed_t output_buf[196];    // 14×14 output

// Engine operates on provided memory
fx_matrix_t input, kernel, output;
fx_matrix_attach(&input, input_buf, 16, 16);
fx_matrix_attach(&kernel, kernel_buf, 3, 3);
fx_matrix_init(&output, output_buf, 14, 14);

fx_conv2d(&input, &kernel, &output);  // No allocation inside
```

**Benefits:**
- No heap fragmentation
- Predictable memory footprint
- Static analysis possible (required for DO-178C Level A)
- No allocation failure paths to handle

### 4.2 Stack Usage

All operations use O(1) stack space:
- Local variables: `<10 bytes` per function
- No recursion
- No variable-length arrays (VLAs)

### 4.3 Matrix Memory Layout

Matrices use row-major ordering for cache efficiency:

```
Logical View:          Memory Layout:
┌─────────────┐        ┌───┬───┬───┬───┬───┬───┐
│ [0,0] [0,1] │   →    │ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │
│ [1,0] [1,1] │        └───┴───┴───┴───┴───┴───┘
│ [2,0] [2,1] │         Element [i][j] at index: i * cols + j
└─────────────┘
```

---

## 5. Determinism Guarantees

### 5.1 Sources of Determinism

| Aspect | Implementation | Guarantee |
|--------|----------------|-----------|
| **Arithmetic** | Q16.16 fixed-point | Bit-perfect across platforms |
| **Loop Order** | Dimension-based, not data-based | Fixed iteration count |
| **Memory** | Caller-provided buffers | No allocation variance |
| **Comparisons** | Integer comparisons only | No floating-point edge cases |
| **Hash Tables** | Index-ordered iteration | Deterministic traversal |

### 5.2 What We Explicitly Avoid

- Floating-point operations in inference path
- SIMD instructions (optional optimization path exists)
- Data-dependent branching in hot paths
- Dynamic memory allocation
- Recursion
- Global mutable state

### 5.3 Timing Determinism

Execution time is dimension-dependent, not data-dependent:

```
Operation         | Time Complexity      | Data Dependency
------------------|----------------------|------------------
Matrix Multiply   | O(N × M × P)         | None (fixed iterations)
Convolution       | O(OH × OW × KH × KW) | None (fixed iterations)
Max Pooling       | O(H × W)             | None (comparison only)
ReLU              | O(N)                 | None (branchless possible)
```

**Measured Performance** (from `tests/benchmarks/`):
- Conv2D (16×16 → 14×14): ~13-14μs, <5% P95 jitter
- MatMul (10×10 × 10×10): ~6μs, <5% P95 jitter

---

## 6. Complete Inference Example

The `examples/xor_gate.c` demonstrates a complete neural network:

### 6.1 Network Architecture

```
Input Layer       Hidden Layer        Output Layer
(2 neurons)       (2 neurons)         (1 neuron)

   [A]  ────┬────→  [H1]  ────┬────→  [Out]
            │                 │
   [B]  ────┴────→  [H2]  ────┘
             W1        W2
           (2×2)     (2×1)
```

### 6.2 Forward Pass Operations

```
Step 1: Hidden = Input × W1
        (1×2) × (2×2) = (1×2)

Step 2: Hidden = Hidden + Bias1
        Add bias vector to each row

Step 3: Hidden = ReLU(Hidden)
        Apply max(0, x) element-wise

Step 4: Output = Hidden × W2
        (1×2) × (2×1) = (1×1)

Step 5: Output = Output + Bias2
        Add bias (scalar)

Step 6: Output = ReLU(Output)
        Final activation
```

### 6.3 XOR Solution

The network learns XOR through:

| Input A | Input B | H1 (OR-like) | H2 (AND-like) | Output (XOR) |
|---------|---------|--------------|---------------|--------------|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 2 | 1.1 | 0 |

Logic: `Output = H1 - 2×H2` implements `OR AND NOT AND` = `XOR`

---

## 7. Certification Support

### 7.1 Requirements Traceability

Every component maps to Software Requirements Specifications (SRS):

| Component | SRS Document | Key Requirements |
|-----------|--------------|------------------|
| Fixed-Point | SRS-002 | Q16.16 format, overflow protection |
| Matrix Ops | SRS-003 | GEMM, dot product, 64-bit accumulators |
| Activations | SRS-004 | ReLU, Leaky ReLU, bias broadcasting |
| Convolution | SRS-006 | Valid padding, sliding window |
| Timing | SRS-007 | WCET bounds, jitter limits |
| Pooling | SRS-008 | 2×2 max pooling, stride 2 |

### 7.2 Code-Level Traceability

Headers include traceability markers:

```c
/**
 * @traceability SRS-003.5, SRS-003.6
 */
fixed_t fx_vector_dot(const fixed_t* a, const fixed_t* b, uint16_t len);
```

### 7.3 Compliance Mapping

| Standard | Domain | Support Level |
|----------|--------|---------------|
| DO-178C | Aerospace | DAL A capable |
| ISO 26262 | Automotive | ASIL D capable |
| IEC 62304 | Medical | Class C capable |
| IEC 61508 | Industrial | SIL 3 capable |

---

## 8. Limitations and Constraints

### 8.1 Numerical Range

Q16.16 limits:
- **Maximum value**: 32,767.99998
- **Minimum value**: -32,768.0
- **Precision**: 0.0000152588

Neural network weights must be quantized to fit this range.

### 8.2 Supported Operations (Current)

| Supported | Not Yet Supported |
|-----------|-------------------|
| Dense layers (GEMM) | Batch normalization |
| ReLU, Leaky ReLU | Softmax |
| Conv2D (valid padding) | Conv2D (same/full padding) |
| MaxPool 2×2 | Average pooling |
| Bias addition | Dropout (training only) |

### 8.3 Performance Trade-offs

Fixed-point inference is typically:
- **Slower** than optimized floating-point (no SIMD)
- **More predictable** (constant-time operations)
- **More portable** (no FPU required)

The engine prioritizes **correctness over speed**.

---

## 9. Getting Started

### 9.1 Build

```bash
mkdir build && cd build
cmake ..
make
```

### 9.2 Run Tests

```bash
./test_fixed_point      # Arithmetic tests
./test_matrix           # Matrix operation tests
./test_convolution      # Convolution tests
./test_pooling          # Pooling tests
./timing_benchmark      # Performance verification
```

### 9.3 Run Examples

```bash
./xor_gate              # Neural network demo
./edge_detection        # Sobel filter demo
```

---

## 10. Summary

The Certifiable Inference Engine achieves deterministic AI inference through:

1. **Q16.16 Fixed-Point**: Eliminates floating-point variance
2. **Zero Dynamic Allocation**: Predictable memory behavior
3. **Sequential Operations**: No SIMD reordering
4. **Bounded Complexity**: O(1) stack, O(n) time
5. **Complete Traceability**: SRS → Code → Tests

**Result**: Same input produces same output, always, on any platform, forever.

This is the foundation for deploying AI in systems where lives depend on the answer.

---

*Copyright (c) 2026 The Murray Family Innovation Trust. All rights reserved.*
