# Which 16 pixels should a digit classifier keep?

This CPU experiment asks two different questions: how much accuracy survives a
fixed input budget, and would a different training sample select the same inputs?
It uses scikit-learn's bundled Digits data, not MNIST. After installation it
needs no data download, license activation, or cloud solver job.

From the repository root:

```console
python -m pip install . scikit-learn
python example/feature_selection/pixel_stability.py --budget 16 --repeats 5 --seed 42 --json pixels.json
```

1. Reserve 20% of original images for a stratified test set. Draw five
   stratified subsamples from the training set only. Each contains 75% of
   the training images, without replacement within a run.
2. Scale intensities by the known maximum of 16. On each subsample fit a ridge
   readout to one-hot class labels. Pass its weights and the same subsample to
   `FeatureSelectionWrapper`. Local search minimizes the mask QUBO;
   equal minimum and maximum feature counts enforce the requested budget.
3. Count selections per pixel and retain the highest vote counts, breaking
   ties by the smaller row-major index. The mean pairwise Jaccard score is the
   average intersection size divided by union size over distinct pairs of runs.
4. Refit the same ridge classifier on all training images for each final input
   set. Compare the consensus with the full image and the mean of five
   uniformly sampled masks of equal size; none is chosen by test accuracy.

## Reference run

On CPU (PyTorch 2.7.0, scikit-learn 1.6.1), the command above reserved 360
images, leaving 1,437 for training and 1,077 for each mask fit.

| Input | Pixels | Test accuracy |
| --- | ---: | ---: |
| Full image | 64 | 93.89% |
| MAIFS vote | 16 | 83.89% |
| Random masks (mean) | 16 | 73.94% |

Six pixels appeared in every mask, but mean pairwise Jaccard was only 0.473.
Thus a useful consensus does not mean every individual selection is stable.
The JSON includes every mask, an 8-by-8 vote grid, and individual random scores.
Pixel index `i` corresponds to row `i // 8`, column `i % 8` (zero-based).
This is one held-out split with overlapping training subsamples, not a
confidence interval, timing benchmark or demonstration of quantum advantage.

## 中文复现说明

上面的命令会将完整实验写到当前目录的 `pixels.json`。`--budget` 可设为
1 到 64，`--repeats` 至少为 2。先固定预算和种子再运行，不要按测试集结果挑预算。
查看 `pixel_vote_grid` 可知道每个位置被几轮选中；`test_accuracy` 用于比较最终的识别效果。
默认实验中，四分之一的像素比相同预算的随机选择高约 9.94 个百分点，但比使用全部像素低 10 个百分点。
这说明在该划分中筛选有价值，并不意味着减少输入能提高原模型准确率。
