---
trigger: glob
globs: ["src/**/*.cpp", "src/**/*.hpp"]
---

# C++20 High-Performance Computing Rules

- **Standard**: Target C++20 (`-std=c++20`) with zero compiler warnings.
- **`const` Correctness**: Mark parameters, local variables, and member functions `const` wherever mutation is not required.
- **`std::span` over Raw Pointers**: Prefer `std::span<const T>` / `std::span<T>` over raw pointer + length pairs.
- **Zero Hot-Loop Allocations**: Never perform dynamic heap allocations (`new`, `std::vector::push_back` without `reserve`, `std::string` construction) inside simulation or feature-extraction hot loops.
- **Numerical Safety**: Guard all divisions, `log`, `sqrt`, and matrix operations against `NaN`, `Inf`, and division by zero.
