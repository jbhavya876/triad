"""
Defines the binary memory layout for the Fast Path (Rust) Logistic Regression model.
Packs Python floating-point weights into a strict C-representation byte array.
"""
import struct
from pathlib import Path

# Must match the Rust constants exactly
N_FEATURES = 10
N_CLASSES = 3

# The canonical order of classes expected by the Rust Fast Path
CLASS_NAMES = ["mean_reverting", "trending", "crisis"]

def write(filepath: Path, coefficients: list[list[float]], intercepts: list[float], unknown_threshold: float = 0.55):
    """
    Writes the logistic regression weights to a binary file matching the Rust struct:
    
    #[repr(C)]
    pub struct FastClassifierWeights {
        pub coefficients: [[f32; N_FEATURES]; N_CLASSES],
        pub intercepts: [f32; N_CLASSES],
        pub class_order: [u32; N_CLASSES],
        pub unknown_threshold: f32,
    }
    """
    # Flatten coefficients from 2D array (3 x 10) to a 1D array of 30 floats
    flat_coefs = []
    for class_coefs in coefficients:
        flat_coefs.extend(class_coefs)

    # Class order mapping (0: mean_reverting, 1: trending, 2: crisis)
    class_order = [0, 1, 2]

    # Build the strict binary format string
    # <  = Little Endian
    # 30f = 30 Floats (Coefficients)
    # 3f  = 3 Floats (Intercepts)
    # 3I  = 3 Unsigned Integers (Class Order)
    # f   = 1 Float (Unknown Threshold)
    fmt = f"<{N_CLASSES * N_FEATURES}f {N_CLASSES}f {N_CLASSES}I f"
    
    # Pack the Python variables into pure C bytes
    binary_data = struct.pack(
        fmt,
        *flat_coefs,
        *intercepts,
        *class_order,
        unknown_threshold
    )

    # Write to disk
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(binary_data)