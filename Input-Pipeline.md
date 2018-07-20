# Implementing State Of The Art Object Detection Algorithms : Input Pipeline
I am currently in the process of implementing some the most __cutting edge__ object detection algorithms [here](http://github.com/karanchahal/object-detection "object detection") and am going to blog my experience implementing them.

This would be a great opportunity for someone not only to learn how deep learning algorithms are implemented but also informs about what it takes to get something research based like this, __production ready__.

We are going to talk about our input pipeline today. More specifically how we load our data set in Pytorch and generate targets for our machine learning model.

## Loading the Dataset

We are going to be using the Coco Dataset to train the object detection model.

The implementation points are:

1. Load images and bounding box
2. Get images in batches.
3. Generate __Anchors__ for each Image

__Pytorch__ provides an easy API to implement both of these.

### Prerequisites

Install these libraries:

```
pytorch
pycocotools
torchvision
```

### Loading Image ids from COCO

The COCO folks have made a library called __PyCOCO__ library. There is an object called ```COCO``` through which the dataset is accessed.

```python
# path to Coco Dataset
annFile='/annotations/instances_val_2014.json'

# Loading dataset
coco=COCO(annFile)
```


This code snippet gets the image IDs, this function return either all of the dataset or only n number of ids. This n is gven by ```sample``` in the function.
```python
def get_image_ids(sample=None):
    # get all category ids
    catIds = coco.getCatIds()
    imgIds = []
    # appending image ids of each category
    for id in catIds:
       imgIds += coco.getImgIds(catIds=id)

    if sample == None:
        # Returning the entire dataset
        return imgIds
    else:
        # Returning a subset of the dataset
        return imgIds[:sample]

```

Once we have our image ids, we need to load the images and bounding box coordinates.

```Note: In coco , one image can have multiple bounding boxes```


### Loading Image and Bounding Boxes from COCO

To load images and bounding boxes. We do the following. For a specific id.



```python
def loadImageNode(id):
    # get image id 
    img_id = self.imageIds[idx]
    image_node = self.coco.loadImgs(img_id)[0]

    return image_node
```

The __image Node__ will be of the following format
```
{
    'date_captured': '2013-11-20 05:50:03', 
    'height': 512,
    'width': 640,
    'license': 1,
    'file_name': 'COCO_val2014_000000262148.jpg',
    'coco_url': 'http://images.cocodataset.org/val2014/COCO_val2014_000000262148.jpg', 
    'id': 262148, 
    'flickr_url': 'http://farm5.staticflickr.com/4028/4549977479_547e6b22ae_z.jpg'
}
```

Now , from this __image node__ we get the bounding boxes for them with the following code

```python

def getBoundingBoxCoords(id):
    annIds = coco.getAnnIds(imgIds=id, iscrowd=None)
    anns = coco.loadAnns(annIds)
    coordsList = []
    for a in anns:
        coordsList.append(a['bbox'])
    
    return coordsList

```

We get a response as follows for bounding boxes. We extract the bbox array from this json response and return the list of bounding box coordinates

```
[
    {
        'bbox': [132.99, 21.03, 315.59, 110.4], 
        'segmentation': [<segmentation-mask>],
        'iscrowd': 0, 
        'area': 15019.191850000001, 
        'id': 134709, 
        'category_id': 3, 
        'image_id': 262161
    }
]

```

## Loading Dataset in Batches

Pytorch provides a really easy to follow dataset generating module. The entire code for loading the dataset in batches is goven below. It is quite self explanatory.

```python

# Importing the Pytorch Dataset Module
class CocoDatasetObjectDetection(Dataset):
    """Object detection dataset."""

    def __init__(self, imgIds, coco, transform=None):
        """
        Args:
            imgIds (string): image ids of the images in COCO.
            coco (object): Coco image data helper object.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.coco = coco
        self.imageIds = imgIds
        self.transform = transform
        self.bounding_box_mode = bounding_box_mode

    def write_to_log(self,sentence,filename):
        logger.error(str(sentence) + ' writing to log')
        self.word_err_file = open(filename, "a+")
        self.word_err_file.write(sentence + '\n')
        

    def __len__(self):
        return len(self.imageIds)

    def __getitem__(self, idx):
        # logger.warning("Generating sample of annotation id: " + str(self.annIds[idx]))

        img_id = self.imageIds[idx]
        image_node = self.coco.loadImgs(img_id)[0]

        return image_node


# Load the Dataset here
def main():
    batch_size = 1
    imgIds = get_image_ids()
    train_ids, val_ids = get_test_train_split(imgIds,percentage=0.05)
    train_ids = train_ids[:10]
  
    train_dataset = CocoDatasetObjectDetection(
                    imgIds=train_ids,
                    coco=coco
                )
    train_dataloader = torch.utils.data.DataLoader(
                    train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=1,
                    collate_fn=collate_fn
                )

    for i,img_nodes in enumerate(train_dataloader):
        
        # do extra stuff here
```

## Anchors

What are anchors ?

Anchors are meant to denote a set of regions in an image. Anchors are
simply __rectangular crops__ of the image. These anchors can be of different
sizes and aspect ratios. In practice, at a single pixel in an image, 3
areas with 3 aspect ratios each are cropped out. The authors use
areas/scales of __32px, 64px and 128px__ and aspect ratios of __:1, 1:2, 2:1__.
Hence , __9__ anchors are cropped out from each pixel of the image.
In the paper, anchors are not cropped for every pixel in the image,
Anchors are _cropped out after every few pixels in a sliding window_
fashion. The number of pixels after which a new set of anchors would be
cropped out are decided by what was the __compression factor__ of the
feature map. In VGG Net , that number is 16.
Hence, anchors cover each and every region of the image quite well.
__Faster RCNN__ uses the concept of anchors to cover a _high percentage_ of
regions in an image.

## Anchor Generation

To generate anchors, we take the image __width, height and the compression factor__.

The code for this is given below

```python

def getAnchorsForPixelPoint(i,j,width,height):
    ''' 
     Generates 9 anchors for a single pixel point. Each anchor has 4 coordinates.
     The center x,y, coordinate and the height and the width. These 9 anchors are 
     generated
     by taking 2 aspect ratios and 3 scales.
      Arguments:
        i: (int) . Top left x coordinate of anchor 
        j: (int) - Top left y coordinate of anchor 
        width: (int) . Width of the image
        height: (int) - Height of the image
      Returns:
        anchors: [ [int,int,int,int] ] An list of lists. Each interior list has 
          4 ints.
        the [int,int,int,int] is => [Top Left x, y, Height, Width]
    
     Throws error if the arguments are not of type int
     ''' 

    assert(isinstance(i, int)),"i coordinate should be of type int"
    assert(isinstance(j,int)),"j coordinate should be of type int"
    assert(isinstance(width, int)),"Width should be of type int"
    assert(isinstance(height,int)),"Height should be of type int"

    anchors = [] 
    scales = [16,32,64,128,256,512]
    aspect_ratios = [ [1,1],[2,1],[1,2] ]
    for ratio in aspect_ratios:
        x = ratio[0]
        y = ratio[1]

        for scale in scales:
            w = x*(scale)
            h = y*(scale)
            anchors.append([i,j,w,h])
    
    return anchors


```

One tip during the loading of input pipeline is to __always__ try to visualise what you're doing. let's visualise our __anchors__ for an image. The compression factor has been bumped up to not let the anchors crowd each other too much.

This image denotes anchors generate around some pixels.

![Anchors]( https://raw.githubusercontent.com/karanchahal/object-detection/develop/wiki/images/anchors.png "Anchors")

### Anchors Centres

We can also visualise __anchor centres__ here

![Anchors]( https://raw.githubusercontent.com/karanchahal/object-detection/develop/wiki/images/anchorc.png "Anchors")


# Calculating Targets for These Anchors

Now, that we have generated our anchors for a single image, there are two things we want the network to predict for each anchor.

1. The _class_ of the anchor - Whether it is a background, or a particular object.

2. The _modifications to the dimensions of the anchor_ to better fit the object - As objects in an image can be present anywhere in the image, the anchors (which are __predefined crops__ in an image) need to be modified slightly to better fit the object.


We shall call these two things the __class predictions__ and the __bounding box offsets__.

## Class predictions

To calculate class predictions for an anchor, we take this _anchor_ and all the __ground truth objects__ as input into our function. 

We want to calculate the probability of an anchor _belonging to_ an object class. In other words , we want to place the anchor to an object class with which it __overlaps the most__ with. If it doesn't overlap much with any ground truth object, we place that anchor in the _background_ class.

To calculate this __degree of overlap__ we use IOU as the metric.

### Intersection over Union (IOU)

![IOU](https://www.pyimagesearch.com/wp-content/uploads/2016/09/iou_equation.png)

IOU provides a very nice way of measuring how much an object overlaps with another object. 

We calculate IOU as follows using this function.

```python
def calculateIOU(anchor,ob):
    '''
      This function calculates IOU for a two bounding boxes. This is used to
      calculate the amount two boxes are similiar. Intersection over Union (IOU)
      is used as the metric to calculate this.
      
      Arguments:
        1. anchor: [int,int,int,int] : Top left x,y coordinate, width and height
            of anchor
        2. ob : [int,int,int,int] : Top left x,y coordinate, width and height
            of bounding box.
      Returns:
        1. iou: (float) - The intersection over union of these two boxes.
    '''
    assert(isinstance(anchor,list)), "The anchor sent in should be a list"
    assert(isinstance(ob, list))," The bounding box/ ground truth object should be a list"
    assert(len(ob) >= 4), "The length of bounding box list should be atleast 4"
    assert(len(anchor) >= 4), "The length of anchor list should be atleast 4"
    assert(isinstance(anchor[0],int)), "The anchor list should consist of 4 ints"
    assert(isinstance(ob[0],int)), "The anchor list should consist of 4 ints"
    
    
    a_x,a_y,a_w,a_h = anchor[0],anchor[1],anchor[2],anchor[3]
    x,y,w,h,category = ob[0],ob[1],ob[2],ob[3],ob[4]
    
    # getting right bottom coordinates of anchor
    a_x_r = a_x + a_w
    a_y_r = a_y + a_h
    
    # getting right bottom coordinates of ground truth object
    x_r = x + w
    y_r = y + h
    
    
    '''
      Calculating overlap. One solution checks if rectangles overlap via 
      https://www.geeksforgeeks.org/find-two-rectangles-overlap/
      If no, ,the intersection is zero.
      if yes ,then intersection is calculated as in
      https://www.geeksforgeeks.org/total-area-two-overlapping-rectangles/
    ''' 
    
    # checks If one rectangle is on left side of other or if one rectangle is 
    # above one another
    intersection = 0
    if not (a_x>x_r or x>a_x_r) and not (a_y>y_r or y>a_y_r):
      # intersection is calculated if rectangles overlap
      side1 = min(a_x_r,x_r) - max(a_x,x)
      side2 = min(a_y_r,y_r) - max(a_y,y)
      intersection = side1*side2
	 
      
    union = (a_h * a_w) + (h * w) - intersection
   
    return float(intersection/union)
    
```

This function gives the IOU between two rectangular boxes.

Now, once we have this IOU metric, we can decide what class to give the anchor. A very simple notation is followed.

1. The highest IOU for an anchor and bounding box is calculated. If this IOU > 0.5 we assign the anchor the class of the corresponding bounding box.

2. If IOU with any ground truth object is less than 0.5, we assign the anchor the background class.

Hence , now each anchor has the following target data: 

```json
{
"coords": "[left top x, left top y, width, height]",
"iou": "iou_value",
"class": "class of anchor",
"offsets" : ?
}
```

Which brings us to calculating the offsets for the bounding boxes.

## Bounding Box Offsets

As every anchor is simply a __predefined crop of an image__ and an object can appear at _any point in an image of whatever size_. We need a mechanism to __modify the anchor__ in such a way that it fits the object __better__.

So to do this we calculate our bounding box offsets to an anchor with the ground truth box. The Faster RCNN paper mentions a way to calculate offsets and the Yolo Papers mention another. We are currently following the Faster RCNN method. In the future, the YOLO method will be tested and the best method shall be used. 

The box offsets are calculated as follows as in this function:
 
```python
def calculateOffsets(anchor,ob):
    '''
      This function calculates the offsets for the top left x,y coordinates
      and width and height of the anchor to fit the bounding box better.
      The offsets are calculated as mentioned in the Faster RCNN paper.
      This function is used to calculate the targets for the object detection
      model.The targets are the class prediction and the bounding box offsets.
      This function calculates the offsets.
      Arguments:
        1. anchor : ([int,int,int,int]) : The top left x,y coordinate and 
            width and height.
        2. Ground truth object: ([int,int,int,int]) : The top left x,y 
            coordinate and width and height.
      Returns
        1. offsets: ([float,float,float,float]) : The offsets for top left x,y 
        coordinate and width and height. 
    '''
    
    assert(isinstance(anchor,list)), "The anchor sent in should be a list"
    assert(isinstance(ob, list))," The bounding box/ ground truth object should be a list"
    assert(len(ob) >= 4), "The length of bounding box list should be atleast 4"
    assert(len(anchor) >= 4), "The length of anchor list should be atleast 4"
    assert(isinstance(anchor[0],int)), "The anchor list should consist of 4 ints"
    assert(isinstance(ob[0],int)), "The anchor list should consist of 4 ints"
    
    a_x,a_y,a_w,a_h = anchor[0],anchor[1],anchor[2],anchor[3]
    x,y,w,h = ob[0],ob[1],ob[2],ob[3]
    
    # offsets as stated by the Faster RCNN paper
    t_x = (x - a_x)/a_w
    t_y = (y - a_y)/a_h
    t_w = math.log(w/a_w)
    t_h = math.log(h/a_h)
    
    return [t_x,t_y,t_w,t_h]
    

```

This method of finding the offsets can be broken down as follows:

### Offset for x,y coordinates - ```(x - a_x)/a_w``` 
 We subtract the _x_ coordinate with the _anchor x_ coordinate and divide the whole thing by _anchor width_. This brings us a value that is constrained by the width of the anchor. That is if the value for the offset was 1. Then that meant that the anchor needs to be shifted to the __right__ by a __multiple of the anchor width__. In this case that multiple is __1__. Similarly, for the y coordinate the anchor would be needed to shifted __down__ by a __multiple of the anchor height__ (if the offset was positive).

### Offsets for height and width - ```log(width/anchor_width)```

The offsets for height and width are given by ```log(width/anchor_width)``` and ```log(height/anchor_height)``` respectively. Lets look at the quantity inside the log, ```width/anchor_width``` ,  the resultant value is constrained with the ```anchor_width```. 

_The log value smoothens this value, it helps us make sense of large numbers_ , for more insight on why we use log refer to [here](https://betterexplained.com/articles/using-logs-in-the-real-world/) link.
This method is used in the code as of now.

#### Note
This offset calculation methodology, the anchors can be modified to be translated to any point in the image.

However, _YOLO authors_ pointed out that this was not needed as the anchors covered all parts of the image quite well. Hence, a single anchor should only worry about modifying itself to better fit its __immediate__ surroundings .The offsets should be _constrained_ such that the position of the anchor should be changed __within the grid cell of that anchor__, and not across the _whole_ image. The YOLO method can be read in their paper YOLOv2. 

But for now, we are using the Faster RCNN formulation.

## Conclusion

We generated anchors and loaded the COCO dataset. We shall go more into the actual algorithmic details in future posts. 
If one wants to read more on object detection algorithms, read through the papers embedded in the README of the Facebook __detectron__ repository.

Cheers







