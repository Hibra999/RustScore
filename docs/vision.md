# Vision, detection, and video

Use RustScore to score segmentation masks, bounding boxes, image quality, and synchronized video. Each [metric reference](reference.md) entry shows the expected input shape, options, formula, and a worked result.

## Semantic segmentation

Pass one 2D or 3D integer label mask per input. The masks must share an axis order and shape. Background uses label `0`. Use `ignore_index` for unlabeled reference pixels. A class absent from both masks has IoU `-1` in the per-class result and is omitted from the mean. [Mean IoU](reference/segmentation.md#mean_iou) · [Generalized Dice](reference/segmentation.md#generalized_dice_score)

For batches, supply one sample per leading-axis entry. Index masks contain a class ID at each pixel. One-hot masks add a class axis immediately after the batch axis. Batch Dice can return each sample's class scores or aggregate them, and batch mean IoU can return one score per class. [Batch Dice](reference/segmentation.md#torchmetrics_dice_score) · [Batch mean IoU](reference/segmentation.md#torchmetrics_mean_iou)

## Object detection

Pass boxes as `[x_min, y_min, x_max, y_max]` on the same coordinate scale. IoU and its generalized, distance, and complete variants compare aligned boxes by default. Set `pairwise=True` in Python or `pairwise=TRUE` in R for a matrix whose rows are reference boxes and columns are predicted boxes.

For a labeled report across images, supply aligned `reference_detections` and `predicted_detections` lists. Each image contains rows of the form `[x_min, y_min, x_max, y_max, class_id]`. The default compares boxes with the same class ID. Enable `class_metrics` to get an overall score and one score per class. [Labeled IoU](reference/detection.md#torchmetrics_intersection_over_union)

For COCO-style mAP, include the image ID, class ID, and prediction confidence. This release reports overall bounding-box mAP for non-crowd references. Each threshold uses greedy matching by descending confidence within an image and class. [Bounding-box IoU](reference/detection.md#intersection_over_union) · [Mean average precision](reference/detection.md#mean_average_precision)

For an area-stratified COCO report, group your detections by image. A reference instance contains its region, class ID, and optional crowd flag and reference area. Each prediction includes its region, class ID, and confidence. Use boxes with `iou_type="bbox"` or binary masks with `iou_type="segm"`. The report includes precision and recall by object size. [COCO detection report](reference/detection.md#coco_detection_report)

For panoptic quality, each pixel carries a category ID and an instance ID. Supply a batch of masks and identify the categories that use instance IDs (`things`) and those that use a single segment per category (`stuffs`). [Panoptic quality](reference/detection.md#panoptic_quality)

## Image distributions

FID, KID, and MiFID take one feature vector per image. Inception Score uses the classifier's output per image. Keep the checkpoint, preprocessing, extraction layer, and numerical settings fixed when comparing runs. The input pipeline supplies the model outputs. [FID](reference/image.md#frechet_inception_distance) · [KID](reference/image.md#kernel_inception_distance) · [Inception Score](reference/image.md#inception_score)

## Perceptual comparisons from features

LPIPS and DISTS use paired layer maps in channel, height, width order and the checkpoint's learned channel weights. ARNIQA uses the encoder features at full and half scale and the corresponding linear regressor. Perceptual path length pools distances computed along latent paths by the generator pipeline. Keep all model and preprocessing settings fixed between comparisons. [LPIPS](reference/image.md#lpips_from_features) · [DISTS](reference/image.md#dists_from_features) · [ARNIQA](reference/image.md#arniqa_from_features) · [Perceptual path length](reference/image.md#perceptual_path_length_from_distances)

The image PSNR variant can reduce selected tensor axes or pool the full tensor. Planar SSIM uses reflection padding and can return the full local score map, which helps locate regions that change between inputs. Supply clipping bounds or an explicit intensity range when comparing different frames or image sets. [Tensor PSNR](reference/image.md#peak_signal_noise_ratio) · [Planar SSIM](reference/image.md#structural_similarity_index_measure)

For volumes, supply shape `(batch, channels, depth, height, width)`. SSIM and MS-SSIM accept a scalar window or one setting per spatial axis in depth, height, width order. The MS-SSIM scales pool along all three spatial axes. Use the same axes and intensity range for both tensors. [Volumetric SSIM](reference/image.md#structural_similarity_index_measure) · [MS-SSIM](reference/image.md#multiscale_structural_similarity_index_measure)

`vmaf_from_features` reads a libvmaf model JSON and applies its RBF regressor directly in Rust. Arrange the extracted values in `model_dict.feature_names` order. In Python, pass the model text read from disk. In R, combine the lines with `paste(readLines(path), collapse = "\n")`. Use the matching libvmaf feature extractor settings for all frames. [VMAF feature inference](reference/video.md#vmaf_from_features) · [Official vmaf_v0.6.1 model](https://github.com/Netflix/vmaf/blob/v3.0.0/model/vmaf_v0.6.1.json)

## Aligned video

Supply clips in time, height, width order, with a final channel axis for color. Synchronize the clips and decode them to the same frame grid and intensity range before scoring. Global PSNR uses the squared errors of every pixel and frame. Frame-mean PSNR averages individual decibel scores. Video SSIM averages individual frame SSIM scores.

`vmaf_mean` pools frame scores produced by a separate VMAF run. Keep the libvmaf version and model fixed across comparisons. This interface accepts the frame scores directly. [Video PSNR](reference/video.md#video_psnr) · [Video SSIM](reference/video.md#video_ssim) · [VMAF pooling](reference/video.md#vmaf_mean) · [libvmaf model guide](https://github.com/Netflix/vmaf/blob/v3.0.0/resource/doc/models.md)
