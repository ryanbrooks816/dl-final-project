# Camera selection and silhouette reconstruction

How much does the choice of camera change the surface we can recover with only a few photographs? These two experiments use calibrated cameras and annotated silhouettes from NaturalTransRecon.  Selection rules defined in camera-coverage notebook. 


## Learning which camera to use next

The selector starts with three silhouettes and chooses additional cameras one at a time. Each test object is held out of training. We evaluated the four synthetic objects at five and ten views, using ten matched starts on each object. At five views, the pose-only network reduced mean surface error from 1.0243% to 0.9975% of the reference mesh’s bounding-box diagonal. It beat uniform spacing on 23 of the 40 starts. At ten views it won 28 of 40. Adding features of the estimated shape gave no consistent improvement. [Executed notebook](next_camera/selection.ipynb) · [Figure](next_camera/results/next_view_results.png) · [Reproduction instructions](next_camera/README.md)

### Comparing four rules at ten views

On pig and dog, we repeated the uniform, elevation, random and clustered rules for 20 selection seeds. Even the best clustered result had higher surface error than the worst uniform result on each object. The RGB reconstructions also ranked clustering last on both objects. The silhouette studies report surface error as a percentage of the reference diagonal. The RGB study reports the sum of the two directional distances in scene units. [Figure](ten_view_hulls/ten-view-results.png) · [Per-seed results](ten_view_hulls/results/trials.csv) · [Reproduction instructions](ten_view_hulls/README.md) · [RGB scoring code](../reconstruction/chamfer.py)