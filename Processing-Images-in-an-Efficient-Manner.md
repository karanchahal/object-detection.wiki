
# Choice Of Library
This software will use __Open CV__ for all of it's image transformations. One of the central goals of this project is to be __fast__. 

Across the internet it has been established that __OpenCV__ is the _fastest_ tool for dealing with images. Other python libraries like _PIL_, _sk-image_ are good to get something done quick, but aren't as good for production systems. Open CV has API's in _C++, Python and a lot of languages_. This makes it a ideal fit to when we want to port our framework.

Open CV consistently gives a __10-100x__ boost in performance compared to these other libraries.

The one _disadvantage_ of using OpenCV is it has really _bad/obscure documentation_ for even the simplest things. To make this process simpler for the newcomer, the page shall keep _track of all transformations done with OpenCV in this project_.

For those who're looking for comparisons between opencv and other libraries , [this](https://www.kaggle.com/vfdev5/pil-vs-opencv) might come in handy. read more about OpenCV [here](https://opencv.org/)


# Building OpenCV

# Operations

Here, we list simple transformations done using OpenCV in the Python API. We keep a few core princicples when interacting with images.

1. The images should be __numpy__ arrays
2. The images should be in __RGB__ format.
3. Images should be __normalised__ between 0 and 1. That is we divide the image pixels by 255.


## Reading an Image

We read in an image using the standard OpenCV function

```python
flags = cv2.IMREAD_UNCHANGED+cv2.IMREAD_ANYDEPTH+cv2.IMREAD_ANYCOLOR # flags for images
img = cv2.imread('path-to-file.jpg',flags)
```

We read in an image and then normalise it by dividing the pixels by 255. We also convert them into float32 values.
```python
im = cv2.imread(str(path), flags).astype(np.float32)/255
```

OpenCV always returns an image in a Numpy array format and in the __BGR__ format. This is especially important, all other libraries expect the image to be in __RBG__ format. Hence, we always convert images read to the RGB format for uniformity.

```python
cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
```

So to sum it up, after reading an image , we always get a __float32 numpy array__
