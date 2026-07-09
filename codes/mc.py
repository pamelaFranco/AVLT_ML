# Hierarchical clustering
#
# Author:      Dr. Pamela Franco
# Time-stamp:  2024-05-27
# E-mail:      pamela.franco@unab.cl /pafranco@uc.cl
# Python 3.13 compatible
###############################################################################
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
semilla = np.random.seed(92)
import warnings
warnings.filterwarnings("ignore")
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
import re
###############################################################################
# Load data
newData = 'MS_new_data.csv'
df = pd.read_csv(newData)
X = df.drop(['Label'], axis=1)
y = df['Label'].values
classes = ['HC_CP','RRMS_CP','RRMS_CI']
df = X.rename(columns = lambda x:re.sub('[^*A-Za-z0-9_ ]+', '', x))
feature_names = list(df.columns)
###############################################################################
# Hierarchical clustering
correlation_matrix = X.corr()
plt.rcParams["figure.figsize"] = [10.50, 10.50]
plt.rcParams["figure.autolayout"] = True
plt.rc('text', usetex=True)
plt.rc('font', family='serif')
column_labels = X.columns.tolist()
plt.show()
# Set font scale for smaller labels
sns.set(font_scale=0.4) 
g = sns.clustermap(correlation_matrix,  cmap='coolwarm', 
                 tree_kws={'colors':[(1,0,0,1)]*23+[(0,1,0,1)]*21+[(0,0,1,1)]*22+[(0,0,0,1)]*34},
                 xticklabels=X.columns, yticklabels=X.columns)
g.fig.subplots_adjust(right=0.7)
g.ax_cbar.set_position((0.75, .02, .03, .12))
g.ax_cbar.set_ylabel('R', rotation=270)
plt.savefig('clustermap.pdf')
plt.savefig('clustermap.png')

# Dendogram
from scipy.cluster import hierarchy
column_labels = correlation_matrix.columns.tolist()
fig = plt.figure(figsize=(10, 6))
dendrogram = hierarchy.dendrogram(hierarchy.linkage(correlation_matrix, method='ward'),
                                  labels=column_labels, orientation="top")
plt.show()
fig.savefig('hierarchicalclustering.pdf')