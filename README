## README: Pediatric Bone Age Assessment

This project focuses on automating **pediatric bone age estimation** using the **Inception V3** architecture. By integrating specific data augmentation and preprocessing techniques, the model provides an accurate alternative to traditional manual evaluation by radiologists.

---

### Project Overview

* 
**Goal**: Develop a robust deep learning model to predict bone age from pediatric X-ray images.


* 
**Core Model**: Inception V3.


* 
**Baseline**: Compared against a standard **MobileNetV3** model which achieved a mean absolute error (MAE) of ~20 months.


* 
**Performance**: Successfully reduced the MAE to **8.9 months** through optimized data augmentation.



### Methodology

* 
**Bias Reduction**: Analyzed metadata to identify age and gender distribution skews. The dataset was balanced by capping overrepresented classes to the 9th highest class size.


* 
**Data Augmentation**: Simulated common X-ray artifacts to improve model robustness.


* 
**Motion Blur**: Added to 7% of images using a 10-pixel diagonal line convolution.


* 
**Gaussian Blur**: Added to 5% of images using a 5x5 kernel.




* 
**Preprocessing**: Utilized **OpenCV** for edge detection to identify poor contrast/underexposed images.



### Performance Results

| Model Configuration | Mean Absolute Error (MAE) |
| --- | --- |
| MobileNet (Standard) | ~20.0 months 

 |
| Inception V3 (Original Data) | 9.9 months 

 |
| Inception V3 (Bias Reduced) | 10.5 months 

 |
| **Inception V3 (Augmented & Reduced)** | <br>**8.9 months** 

 |

### Future Work

* Evaluate model performance on adult X-ray datasets.


* Expand capabilities to detect fractures, tumors, and bone density.


* Refine preprocessing to remove non-biological artifacts like handedness labels or physical debris.