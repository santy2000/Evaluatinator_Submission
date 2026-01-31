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

from scipy.interpolate import SmoothBivariateSpline


def predict(train_df, test_df):
    X_train = train_df.drop("z", axis=1)
    y_train = train_df["z"]
    X_test = test_df.drop("z", axis=1)

    spline = SmoothBivariateSpline(
        X_train.iloc[:, 0], X_train.iloc[:, 1], y_train, bbox=[-1.001, 1.001, -1.001, 1.001], s=0
    )
    predictions = spline(X_test.iloc[:, 0], X_test.iloc[:, 1], grid=False)
    if train_df["z"].nunique() <= 2:
        predictions = (predictions > 0.5).astype(int)

    return predictions
