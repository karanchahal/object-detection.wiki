Every project needs a roadmap.

Here is ours..


## Build a prototype in _Pytorch_

The first order of business is to build and test out our state of the art model in Pytorch. Pytorch is an easy to use framework that supports __rapid research__ and __experimentation__. Hence, this library would be a good choice to start our project with.
We need to support transfer learning , hence the architecture for our model should be compliant with pretrained versions found on the internet (high quality Nasnets and RetinaNets)


## Software in Containers

This software aims to be very portable. Hence to support this , __Docker__ and __Kubernetes__ will be used to bootstrap and deploy the project. A robust CI-CD system needs to be put into place to support rapid development.

## Readying Software for Production

Once we have a model that works, we need to port it to work in a variety of production environments.

These environments include

1. Resource constrained embedded devices/mobile devices.

2. Distributed systems like clouds/servers.

These environments require the software to be optimised for them.
Pytorch isn't the tool for choice for production systems. Hence, we would need to port our systems to Tensorflow.

## Efficiency and Accuracy

To make our model efficient , we will do the following things.

1. Convert Pytorch code to Tensorflow code/ Caffe code
2. Convert __model to C++__ for better speed gains.

Tensorflow / Caffe are better suited for production systems as they give the capability of our model to be distributed to a variety of devices due to them forming a graph representation of the model.
1. This graph representation can be broken up to run on multiple devices for increased scalability.
2. Tensorflow/Caffe support porting models to mobiles/embedded systems/servers with ease.

Converting the system to __C++__ is key as running inference on a variety of devices needs to be real time.

## Compressing the Model

To support multiple devices, keeping the model size __down__ is crucial. To do this , the model needs to be __compressed / pruned__. This is a fairly standard practice. Techniques like:

1. __Quantisation__ -  Running neural networks on _low precision data types_ (float16/ bytes)
2. __Pruning__ - Model Pruning is important as it has been observed that ~40% of the nodes in the network _do not contribute in the prediction_.

For model compression , the following papers will be followed:

1. [Paper 1](http://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html)

2. [Paper 2](https://arxiv.org/abs/1806.08342)

Source : [Google AI Blog ](https://ai.googleblog.com/2018/07/accelerated-training-and-inference-with.html)

This page shall be updated as we go along.

### Goal

Our aim at the end of the day is to create something like [this](https://medium.com/tensorflow/training-and-serving-a-realtime-mobile-object-detector-in-30-minutes-with-cloud-tpus-b78971cf1193).

But more importantly, to serve as a __learning experience__ for all the people wanting to get a __deeper insight into object detection systems__. 

It seeks to inform about the __internals of object detection__ which most implementations in the view of the author _fail to_.