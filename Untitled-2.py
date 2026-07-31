from __future__ import annotations
import json
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score,
)

SEED = 42
DATA_PATH = Path("D:\\VScode\\online_shoppers_intention.csv")
FIG_DIR = Path("figures")
RES_DIR = Path("results")
MULTI_CAT = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType"]