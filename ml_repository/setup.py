"""
Setup script for Real Estate Deduplication ML Project
"""
from setuptools import setup, find_packages

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="real-estate-deduplication",
    version="0.1.0",
    description="Machine Learning system for real estate listing deduplication",
    author="Your Team",
    author_email="team@example.com",
    packages=find_packages(exclude=["tests", "notebooks", "scripts"]),
    install_requires=requirements,
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)

