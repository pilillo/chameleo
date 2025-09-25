#!/usr/bin/env python3
"""
Test runner script for Chameleo framework.
"""

import subprocess
import sys
import os


def run_tests():
    """Run all tests with coverage."""
    print("Running Chameleo test suite...")
    print("=" * 50)
    
    # Change to project directory
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)
    
    # Run tests with coverage
    cmd = [
        sys.executable, "-m", "pytest",
        "tests/",
        "-v",
        "--cov=chameleo",
        "--cov-report=term-missing",
        "--cov-report=html:htmlcov",
        "--cov-report=xml:coverage.xml",
        "--tb=short"
    ]
    
    try:
        result = subprocess.run(cmd, check=True)
        print("\n" + "=" * 50)
        print("✅ All tests passed!")
        print("Coverage report generated in htmlcov/")
        return 0
    except subprocess.CalledProcessError as e:
        print("\n" + "=" * 50)
        print("❌ Tests failed!")
        return e.returncode


def run_unit_tests():
    """Run only unit tests."""
    print("Running unit tests...")
    cmd = [
        sys.executable, "-m", "pytest",
        "tests/test_models.py",
        "tests/test_metrics.py",
        "tests/test_conversion.py",
        "-v"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("✅ Unit tests passed!")
        return 0
    except subprocess.CalledProcessError as e:
        print("❌ Unit tests failed!")
        return e.returncode


def run_integration_tests():
    """Run only integration tests."""
    print("Running integration tests...")
    cmd = [
        sys.executable, "-m", "pytest",
        "tests/test_integration.py",
        "tests/test_benchmarks.py",
        "-v"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("✅ Integration tests passed!")
        return 0
    except subprocess.CalledProcessError as e:
        print("❌ Integration tests failed!")
        return e.returncode


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "unit":
            sys.exit(run_unit_tests())
        elif sys.argv[1] == "integration":
            sys.exit(run_integration_tests())
        else:
            print("Usage: python run_tests.py [unit|integration]")
            sys.exit(1)
    else:
        sys.exit(run_tests())
