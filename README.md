### U-Net Learnings

Note: taking stride = 1 by default (how many rows/cols the kernel should jump)

Formula for conv: *output_size = floor((input_size + 2 x padding - kernel_size) / stride) + 1*

1. If I convolve, on let's say n * n image, with a kernel of k * k, then my final image will be of dimension (n - k + 1) * (n - k + 1).

2. In U-Net, we are using a 3*3 kernel starting with a 572 * 572 image, that's why on convolving we are getting n - k + 1, i.e., 572 - 3 + 1 = 570 * 570 image.

3. In the whole downsampling and upsampling, during convolution we will be using a 3 * 3 kernel only.

4. Kernel can be 4*4, or 5*5, that depends. It's basically that as you increase the dimension of the kernel, it starts to compress more data in less space. On increasing the kernel dimension too much, it will try to compress a lot of data in a small space and eventually much more data will be lost.

5. In further downsampling steps, we use a maxpool layer of some dimension d. Remind you that convolution is to extract feature maps, max pooling is to increase rich feature density. In a d*d space, maxpool takes the maximum pixel value and maps it to the map it creates. I.e., if the image is n * n, and max pool is d*d, then the final image will be (n / d) * (n / d). Note that max pool is only applicable when n / d belongs to Integers.

6. We add ReLU in between to make sure that we don't get any negatives, as pixel values are positive 0-255, and Conv2d's random weights can be negative, so on convolving, that's a linear operation, multiply and add. Without ReLU, multiple Conv2d's, at the end, will just be a linear transformation, we will lose all the representational power of having a "deep" network, it would be no better than one layer. That's why we add ReLU, it makes negative values zero and adds non-linearity to the whole process.

7. Padding = 1 in double conv2d was not introduced in the original paper, it's just that people started adding padding = 1, so that according to the formula, the output size becomes equal to the input size (with kernel_size = 3 and stride = 1, as stated in the original paper).

8. What are channels? Channels are basically feature maps. More channels = more distinct patterns the layer can detect, but also more parameters and more compute. You can go from 1 channel to 64 channels. Think of it this way: you have an image and you initialize 64 kernels with randomized weights, now these 64 kernels will produce 64 feature maps, all stacked together, of the same dimensions, these are called channels.

9. ConvTranspose2d is an upsampling operation, the mirror image of a regular convolution. Where a normal strided conv shrinks spatial size, a transposed conv grows it.

10. U-Net's decoder (upsampling step) is about to concatenate this upsampled feature map with the corresponding encoder (downsampling step) feature map via a skip connection. The encoder's matching layer also has in_channels // 2 channels. So by halving here, after concatenation, you end up back at the right total channel count for the next DoubleConv.

11. The out layer is basically a linear function, with learnable parameters, it convolves with kernel = 1, so basically it takes all the 64 channels as features and outputs out_channels = num_classes. At every single pixel location, you have a 64-number "feature fingerprint" coming out of the last UpSample block. The 1×1 conv is a tiny learned function, basically a per-pixel linear classifier, that reads that 64-number fingerprint and outputs num_classes numbers, one raw score per class, for that exact pixel.
