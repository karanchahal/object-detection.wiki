
# Choice Of Library
This software will use __Open CV__ for all of it's image transformations. One of the central goals of this project is to be __fast__. 

Across the internet it has been established that __OpenCV__ is the _fastest_ tool for dealing with images. Other python libraries like _PIL_, _sk-image_ are good to get something done quick, but aren't as good for production systems. Open CV has API's in _C++, Python and a lot of languages_. This makes it a ideal fit to when we want to port our framework.

Open CV consistently gives a __10-100x__ boost in performance compared to these other libraries.

The one _disadvantage_ of using OpenCV is it has really _bad/obscure documentation_ for even the simplest things. To make this process simpler for the newcomer, the page shall keep _track of all transformations done with OpenCV in this project_.

For those who're looking for comparisons between opencv and other libraries , [this](https://www.kaggle.com/vfdev5/pil-vs-opencv) might come in handy. read more about OpenCV [here](https://opencv.org/)


# Building OpenCV

# Operations

Here, we list simple transformations done using OpenCV in the Python API

## Reading an Image
