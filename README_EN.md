# Digital Image Processing System

[Chinese Version](README.md)

## Project Overview

This project is a Python-based digital image processing system that implements core digital image processing features and handwritten digit recognition. The system uses PyQt5 for the graphical user interface, OpenCV and NumPy for image processing, and scikit-learn and scikit-image for feature extraction and classification.

The system includes the following functional modules:

- Basic image processing operations
- Digital image processing based on spatial-domain transformations
- Digital image processing based on frequency-domain transformations
- Morphological image processing
- Handwritten digit recognition

## Requirements

- Python 3.6+
- PyQt5
- OpenCV (opencv-python)
- NumPy
- Matplotlib
- scikit-learn
- scikit-image
- SciPy

## Installation

1. Clone or download this project to your local machine.
2. Install the required dependencies:

```bash
pip install numpy opencv-python matplotlib scikit-learn scikit-image scipy pyqt5
```

3. Run the main program:

```bash
python main.py
```

## Module Details

### 1. Basic Image Processing Operations

This module implements the following basic image operations:

- Image loading and display
- Image saving
- Image format conversion
- Image scaling, rotation, and cropping
- Image histogram display and analysis
- Image channel splitting and merging
- Brightness and contrast adjustment
- Noise addition
- Gamma correction

### 2. Digital Image Processing Based on Spatial-Domain Transformations

This module implements image processing methods in the spatial domain:

- Mean filtering
- Gaussian filtering
- Median filtering
- Bilateral filtering
- Laplacian filtering (edge detection)
- Sobel filtering (edge detection)
- Canny edge detection
- Unsharp masking (image sharpening)
- Custom filters
- Histogram equalization
- Adaptive histogram equalization
- Image binarization
- Adaptive threshold binarization
- Otsu automatic thresholding
- Piecewise linear transformation
- Log transformation
- Power-law (gamma) transformation

Recent optimizations:

- Optimized image sizes with OpenCV's `getOptimalDFTSize` function to improve FFT efficiency
- Improved memory management to reduce memory usage when processing large images
- Enhanced numerical stability to avoid NaN and invalid values
- Added detailed error handling for clearer error messages

### 3. Digital Image Processing Based on Frequency-Domain Transformations

This module implements image processing methods in the frequency domain:

- Fourier transform (FFT) and inverse transform
- Spectrum display
- Low-pass filtering (blurring): ideal low-pass, Butterworth low-pass, Gaussian low-pass
- High-pass filtering (sharpening): ideal high-pass, Butterworth high-pass, Gaussian high-pass
- Band-pass / band-stop filtering: ideal band-pass, Butterworth band-pass, Gaussian band-pass
- Homomorphic filtering (for illumination equalization)

### 4. Morphological Image Processing

This module implements image processing methods based on mathematical morphology:

- Erosion and dilation
- Opening and closing operations
- Morphological gradient
- Top-hat and black-hat transforms
- Hit-or-miss transform
- Skeleton extraction
- Connected component analysis
- Watershed segmentation

### 5. Handwritten Digit Recognition System

This module applies the image processing techniques above to handwritten digit recognition:

- Image preprocessing (binarization, denoising, normalization, etc.)
- Feature extraction (HOG features, histogram features, region-based features, contour features, moment features)
- Classifier design and training (KNN, SVM, random forest, MLP)
- Recognition result display and evaluation
- Batch testing and accuracy statistics
- Visualization analysis (confusion matrix, classification report, misclassified samples, learning curves, feature importance)

## Usage

### Main Interface

The main interface includes a menu bar, toolbar, image display area, and functional tabs.

- **Menu bar**: Contains file operations (open, save, save as, exit), edit operations (undo, redo), and help information.
- **Toolbar**: Provides shortcut buttons for common actions.
- **Image display area**: Shows the current processed image.
- **Functional tabs**: Includes five tabs: Basic Operations, Spatial Domain, Frequency Domain, Morphological Processing, and Handwritten Digit Recognition.

### Basic Operations

1. Open an image: Use the "Open" button in the menu bar or toolbar to open an image file.
2. Save an image: Use the "Save" button in the menu bar or toolbar to save the current image.
   - Images are saved by default in the project's `images` folder for easier management.
   - The first time you save an image, a dialog box will appear to let you choose the save location and format.
3. Undo/redo: Use the "Undo" / "Redo" buttons in the menu bar or toolbar to undo or redo operations.
   - The system maintains up to 20 steps of operation history.
   - Undo and redo work globally across all processing modules.
   - A redo-related issue has recently been fixed, and previous undone operations can now be restored correctly.

### Image Processing

1. Select the corresponding functional tab.
2. Set the processing parameters.
3. Click the "Apply" button to execute the processing.
4. The results will be displayed in the image display area.

### Handwritten Digit Recognition

1. Open an image containing handwritten digits.
2. Switch to the "Handwritten Digit Recognition" tab.
3. Choose a preprocessing method, feature extraction method, and classifier.
4. Click the "Recognize" button to start recognition.
5. The recognition results will be displayed in the interface.
6. After training, the system automatically shows visual results, including the confusion matrix, classification report, misclassified samples, learning curves, and feature importance (if supported).

## Project Structure

```text
digital_image_processing/
├── main.py                  # Main entry point
├── utils/                   # Utility functions
│   ├── __init__.py
│   ├── image_io.py          # Image reading and writing
│   └── visualization.py     # Visualization utilities
├── basic_operations/        # Basic operations module
│   ├── __init__.py
│   └── image_operations.py  # Basic image operations
├── spatial_domain/          # Spatial-domain processing module
│   ├── __init__.py
│   ├── filters.py           # Spatial filters
│   └── transformations.py   # Spatial transformations
├── frequency_domain/        # Frequency-domain processing module
│   ├── __init__.py
│   └── fourier.py           # Fourier transform and frequency-domain filtering
├── morphological/           # Morphological processing module
│   ├── __init__.py
│   └── operations.py        # Morphological operations
├── digit_recognition/       # Handwritten digit recognition module
│   ├── __init__.py
│   ├── preprocessing.py     # Preprocessing
│   ├── feature_extraction.py # Feature extraction
│   ├── classifier.py        # Classifier
│   └── evaluation.py        # Evaluation
├── gui/                     # Graphical user interface
│   ├── __init__.py
│   ├── main_window.py       # Main window
│   ├── basic_operations_tab.py  # Basic operations tab
│   ├── spatial_domain_tab.py    # Spatial domain tab
│   ├── frequency_domain_tab.py  # Frequency domain tab
│   ├── morphological_tab.py     # Morphological processing tab
│   └── digit_recognition_tab.py # Handwritten digit recognition tab
├── data/                    # Dataset and sample images
│   └── download_mnist.py    # Download the MNIST dataset
├── models/                  # Saved trained models
└── images/                  # Processed images
```

## Highlights

1. **Complete image processing workflow**: From basic operations to advanced processing, the project provides a complete digital image processing workflow.
2. **Multiple feature extraction methods**: Supports HOG features, histogram features, region-based features, contour features, and moment features, which can be combined.
3. **Multiple classifier options**: Supports KNN, SVM, random forest, and multilayer perceptron classifiers.
4. **Visualization analysis**: Automatically shows the confusion matrix, classification report, misclassified samples, learning curves, and feature importance after training.
5. **Model saving and loading**: Trained models are saved automatically and loaded on the next launch to avoid retraining.
6. **Batch processing support**: Supports batch testing and accuracy statistics.
7. **User-friendly interface**: An intuitive graphical interface that is easy to use.
8. **Comprehensive history management**: Supports up to 20 steps of operation history, with undo and redo available at any time.
9. **Optimized frequency-domain processing**: Memory optimizations for large images improve the efficiency and stability of Fourier transforms.
10. **Smart image saving**: Automatically manages processed images and saves them to the `images` folder by default.

## Development Notes

### Module Design

The system uses a modular design, with each functional module relatively independent and integrated through the main program. Each module has a clear responsibility:

- **utils**: Provides general utility functions such as image I/O and visualization.
- **basic_operations**: Implements basic image operations.
- **spatial_domain**: Implements spatial-domain processing methods.
- **frequency_domain**: Implements frequency-domain processing methods.
- **morphological**: Implements morphological processing methods.
- **digit_recognition**: Implements handwritten digit recognition.
- **gui**: Implements the graphical user interface.

### Recent Optimizations and Fixes

1. **Frequency-domain processing optimizations**:

   - Optimized image sizes with `getOptimalDFTSize` to improve FFT efficiency
   - Used `np.ogrid` instead of `np.meshgrid` to reduce memory usage
   - Used `float32` instead of the default `float64` to reduce memory consumption
   - Added `np.nan_to_num` handling to avoid NaN and invalid values
2. **GUI history management fix**:

   - Updated the `update_image` method to add an `add_to_history` parameter for controlling whether an image is added to the history
   - Set `add_to_history=False` during undo and redo operations to avoid modifying the history
   - Improved history management to ensure undo and redo work correctly
3. **Enhanced image saving**:

   - Added a default save path to the `images` folder
   - Improved the file dialog for a more user-friendly experience

### Extensibility

The system is highly extensible, making it easy to add new image processing methods:

1. Add new processing functions in the relevant module.
2. Add the corresponding UI controls and event handlers in the GUI.
3. Update the module's `__init__.py` file to export the new functions.

### Error Handling

The system has improved error handling, especially in the following areas:

1. Special exception handling has been added to frequency-domain processing to catch OpenCV errors and memory errors.
2. More user-friendly error messages are provided to help users understand issues.
3. Errors are displayed correctly in the GUI to prevent the program from crashing.

## References

- *Digital Image Processing* by Gonzalez and Woods
- OpenCV official documentation: https://docs.opencv.org/
- PyQt5 official documentation: https://doc.qt.io/qt-5/
- scikit-learn official documentation: https://scikit-learn.org/stable/
- scikit-image official documentation: https://scikit-image.org/

## License

This project is for educational purposes only and may not be used for commercial purposes without authorization.

## Donate to the Author

![tip_code](images/tip_code.png)
