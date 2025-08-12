import numpy as np
import matplotlib.pyplot as plt

auc = [0.888, 0.966, 0.941, 0.891, 0.887, 0.932, 0.965, 0.958, 0.897, 0.977, 0.954]  # your 11 AUC values
ap = [0.758, 0.879, 0.882, 0.694, 0.653, 0.803, 0.852, 0.827, 0.727, 0.858, 0.873]
f1 = [0.507, 0.704, 0.822, 0.608, 0.56, 0.557, 0.704, 0.812, 0.528, 0.712, 0.822]


std_auc = [0.109, 0.043, 0.068, 0.071, 0.056, 0.048, 0.036, 0.042, 0.073, 0.02, 0.067]

y = auc
x = [1, 2]

# pairs = [
#     (0, 5), (3, 5),  # VGG+Genomics: Genomics, VGG (Histopathology 1)
#     (1, 6), (3, 6),  # VGG+Transcriptomics
#     (2, 7), (3, 7),  # VGG+Omics
#     (0, 8), (4, 8),  # ResNet+Genomics: Genomics, ResNet (Histopathology 2)
#     (1, 9), (4, 9),  # ResNet+Transcriptomics
#     (2,10), (4,10),  # ResNet+Omics
# ]

# for i, j in pairs:
#     plt.plot(x, [auc[i], auc[j]], 'o-')

# plt.xticks([1, 2], ['Unimodal', 'Multimodal'])
# plt.ylabel('AUC')
# plt.ylim([0.8,1])
# plt.tight_layout()
# plt.show()

fig, axs = plt.subplots(nrows=1, ncols=3)

for y, name, ax in zip([auc, ap, f1], ['AUC', 'AP', 'F1'], axs ): 
    # Unimodal data
    labels = ['Genomics', 'Transcriptomics', 'Omics', 'Histopathology VGG', 'Histopathology ResNet']
    colors = ['xkcd:periwinkle', 'xkcd:rusty orange', 'xkcd:goldenrod', 'black', 'black']
    shapes = ['o', 'o', 'o', 's', '^']  # circle for omics, square/triangle for imaging
    marker_size = 80
    # Plot unimodal points with labels
    for i, (label, color, shape) in enumerate(zip(labels, colors, shapes)):
        ax.scatter(1, y[i], c=color, marker=shape, s=marker_size, zorder=3)
        ax.text(.95, y[i], label, va='top' if 'ResNet' in label else 'center', ha='right', fontsize=8)
    
    # Mapping for multimodal: (omics_idx, path_idx, multimodal_idx)
    multimodal_links = [
        (0, 3, 5),  # VGG+Genomics
        (1, 3, 6),
        (2, 3, 7),
        (0, 4, 8),  # ResNet+Genomics
        (1, 4, 9),
        (2, 4,10),
    ]
    
    # Plot connections and multimodal points
    for omics_i, path_i, multi_i in multimodal_links:
        # Connection lines
        # ax.plot([1,2], [auc[omics_i], auc[multi_i]], c=colors[omics_i], linestyle='-')
        # ax.plot([1,2], [auc[path_i], auc[multi_i]], c='black', linestyle='--' if path_i==3 else '-')
        x_pair = [1, 2]
        y_pair = [y[omics_i], y[multi_i]]
        ax.plot(x_pair, y_pair, c=colors[omics_i], linestyle='-')
        # y_std = [std[omics_i], std[multi_i]]
        # ax.fill_between(x_pair,
        #                     [y - s for y, s in zip(y_pair, y_std)],
        #                     [y + s for y, s in zip(y_pair, y_std)],
        #                     color=colors[omics_i], alpha=0.1, ec=None)
    
        # Line from pathology to multimodal
        y_pair = [y[path_i], y[multi_i]]
        ax.plot(x_pair, y_pair, c='black', linestyle='--' if path_i==3 else '-')
        # y_std = [std[path_i], std[multi_i]]
        # ax.fill_between(x_pair,
        #                     [y - s for y, s in zip(y_pair, y_std)],
        #                     [y + s for y, s in zip(y_pair, y_std)],
        #                     color='gray', alpha=0.1, ec=None)
    
        # Multimodal point
        ax.scatter(2, y[multi_i], c=colors[omics_i], marker=shapes[path_i], s=marker_size, zorder=3)
    ax.set_ylim(0.49, 0.99)
    
    ax.set_xticks([1, 2], ['Unimodal', 'Multimodal'])
    ax.set_ylabel(name)
    ax.set_xlim(0.5, 2.2)
    plt.tight_layout()
plt.show()