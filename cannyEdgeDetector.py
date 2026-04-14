from utils import utils
import canny_edge as ced 

imgs = utils.load_data()

utils.visualize(imgs)

detector = ced.cannyEdgeDetector(imgs, sigma=5, kernel_size=19, lowthreshold=0.09, highthreshold=0.17, weak_pixel=100)

imgs_final = detector.detect()

utils.visualize(imgs_final)