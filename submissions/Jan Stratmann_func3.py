# Copyright (c) 2026 Jan Stratmann
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np
import pywt
from scipy import interpolate
from skimage.restoration import denoise_tv_chambolle


class SparseImageReconstructor:
    def __init__(self, image_shape):
        self.image_shape = image_shape
        self.height, self.width = image_shape

    def create_mask_from_dataframe(self, df):
        mask = np.zeros(self.image_shape, dtype=bool)
        observed_pixels = np.zeros(self.image_shape)

        for _, row in df.iterrows():
            x, y, val = int(row["x"]), int(row["y"]), row["z"]
            if 0 <= x < self.width and 0 <= y < self.height:
                mask[y, x] = True
                observed_pixels[y, x] = val

        return mask, observed_pixels

    def initialize_from_observations(self, mask, observed_pixels):
        y_coords, x_coords = np.where(mask)
        values = observed_pixels[mask]

        if len(values) == 0:
            return np.zeros(self.image_shape)

        # Create grid for interpolation
        grid_y, grid_x = np.mgrid[0 : self.height, 0 : self.width]

        interp_func = interpolate.griddata((x_coords, y_coords), values, (grid_x, grid_y), fill_value=0)
        initial_guess = interp_func

        return initial_guess

    def wavelet_threshold(self, image, threshold):
        coeffs = pywt.wavedec2(image, "db4", level=3)

        coeffs_thresh = []
        coeffs_thresh.append(coeffs[0])

        for detail_coeffs in coeffs[1:]:
            thresh_detail = []
            for coeff in detail_coeffs:
                thresh_coeff = np.sign(coeff) * np.maximum(np.abs(coeff) - threshold, 0)
                thresh_detail.append(thresh_coeff)
            coeffs_thresh.append(tuple(thresh_detail))

        # Reconstruct image
        denoised = pywt.waverec2(coeffs_thresh, "db4")

        # Handle possible size mismatch
        if denoised.shape != image.shape:
            denoised = denoised[: image.shape[0], : image.shape[1]]

        return denoised

    def reconstruct_cs(self, df, lambda_wav=0.05, lambda_tv=0.01, iterations=50):
        mask, observed_pixels = self.create_mask_from_dataframe(df)

        x = self.initialize_from_observations(mask, observed_pixels)

        x = np.clip(x, 0, 255)

        mse_history = []
        for i in range(iterations):
            x_old = x.copy()
            x[mask] = observed_pixels[mask]
            x_wav = self.wavelet_threshold(x, lambda_wav)
            x_tv = denoise_tv_chambolle(x_wav, weight=lambda_tv, channel_axis=None)
            alpha = 0.8  # Relaxation parameter
            x = alpha * x_tv + (1 - alpha) * x_old
            x = np.clip(x, 0, 255)
            x[mask] = observed_pixels[mask]

            mse = np.mean((x - x_old) ** 2)
            mse_history.append(mse)
        return x, mask, mse_history


def predict(train_df, test_df):
    x_min, x_max = train_df["x"].min(), train_df["x"].max()
    y_min, y_max = train_df["y"].min(), train_df["y"].max()
    target_size = 256
    train_df["x"] = ((train_df["x"] - x_min) / (x_max - x_min) * target_size).astype(int)
    train_df["y"] = ((train_df["y"] - y_min) / (y_max - y_min) * target_size).astype(int)

    test_df["x"] = ((test_df["x"] - x_min) / (x_max - x_min) * target_size).astype(int)
    test_df["y"] = ((test_df["y"] - y_min) / (y_max - y_min) * target_size).astype(int)

    reconstructor = SparseImageReconstructor(image_shape=(target_size, target_size))
    recon_cs, mask, mse_history = reconstructor.reconstruct_cs(
        train_df, lambda_wav=0.05, lambda_tv=0.02, iterations=200
    )

    prediction = []
    for _, row in test_df.iterrows():
        x, y = int(row["x"]), int(row["y"])
        if 0 <= x < target_size and 0 <= y < target_size:
            prediction.append(recon_cs[y, x])
        else:
            prediction.append(0.5)  # Out of bounds
    return np.array(prediction)
