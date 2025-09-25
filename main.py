"""
Chameleo: Two-tower neural networks for user-content relevance prediction.

This framework provides tools for building and benchmarking
machine learning models for user-content relevance prediction using
a two-tower architecture with conversion modeling capabilities.
"""

from chameleo import *

def main():
    print("Welcome to Chameleo - Two-Tower Relevance Modeling Framework!")
    print("This framework provides tools for building and benchmarking")
    print("machine learning models for user-content relevance prediction.")
    print("\nAvailable models:")
    print("- TwoTowerModel: Focused feature set (demographics, device, location, history)")
    print("- ConversionTwoTowerModel: Conversion-optimized model")
    print("\nKey features:")
    print("- User and content embedding towers")
    print("- Multiple similarity functions (cosine, dot product, MLP)")
    print("- Conversion modeling with focal loss")
    print("- Simplified feature sets for real-world deployment")
    print("- Synthetic data generation for impressions and conversions")
    print("- Comprehensive evaluation metrics")
    print("- Benchmarking utilities")
    print("\nSee examples/ for usage examples:")
    print("- conversion_modeling_example.py: Full feature set example")
    print("- simplified_conversion_example.py: Simplified feature set example")

if __name__ == "__main__":
    main()
