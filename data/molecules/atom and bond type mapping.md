
```
ZINC dataset atom index in feature -> the real atom index mapping:  {'C': 0, 'O': 1, 'N': 2, 'F': 3, 'C H1': 4, 'S': 5, 'Cl': 6, 'O -': 7, 'N H1 +': 8, 'Br': 9, 'N H3 +': 10, 'N H2 +': 11, 'N +': 12, 'N -': 13, 'S -': 14, 'I': 15, 'P': 16, 'O H1 +': 17, 'N H1 -': 18, 'O +': 19, 'S +': 20, 'P H1': 21, 'P H2': 22, 'C H2 -': 23, 'P +': 24, 'S H1 +': 25, 'C H1 -': 26, 'P H1 +': 27}
ZINC dataset atom index in feature -> the number of times a given atom has been added to the dictionary:  {'C': 4048465, 'O': 551941, 'N': 626877, 'F': 79430, 'C H1': 206432, 'S': 102427, 'Cl': 42872, 'O -': 24276, 'N H1 +': 40290, 'Br': 12722, 'N H3 +': 6788, 'N H2 +': 17571, 'N +': 12139, 'N -': 1527, 'S -': 446, 'I': 888, 'P': 122, 'O H1 +': 5, 'N H1 -': 12, 'O +': 13, 'S +': 4, 'P H1': 2, 'P H2': 1, 'C H2 -': 1, 'P +': 1, 'S H1 +': 2, 'C H1 -': 2, 'P H1 +': 1}
ZINC dataset bond index in feature -> the real bond index mapping:  {'NONE': 0, 'SINGLE': 1, 'DOUBLE': 2, 'TRIPLE': 3}
ZINC dataset bond index in feature -> the number of times a given bond has been added to the dictionary:  {'NONE': 1, 'SINGLE': 4616024, 'DOUBLE': 1580412, 'TRIPLE': 15587}
```

注意，zinc数据集已经经过了对应处理。已经存储在了data/zinc文件夹中。它的格式现在已经比较标准，整体和qm9数据集一致了。

```
asqol dataset atom index in feature -> the real atom index mapping:  {'Br': 0, 'C': 1, 'N': 2, 'O': 3, 'Cl': 4, 'Zn': 5, 'F': 6, 'P': 7, 'S': 8, 'Na': 9, 'Al': 10, 'Si': 11, 'Mo': 12, 'Ca': 13, 'W': 14, 'Pb': 15, 'B': 16, 'V': 17, 'Co': 18, 'Mg': 19, 'Bi': 20, 'Fe': 21, 'Ba': 22, 'K': 23, 'Ti': 24, 'Sn': 25, 'Cd': 26, 'I': 27, 'Re': 28, 'Sr': 29, 'H': 30, 'Cu': 31, 'Ni': 32, 'Lu': 33, 'Pr': 34, 'Te': 35, 'Ce': 36, 'Nd': 37, 'Gd': 38, 'Zr': 39, 'Mn': 40, 'As': 41, 'Hg': 42, 'Sb': 43, 'Cr': 44, 'Se': 45, 'La': 46, 'Dy': 47, 'Y': 48, 'Pd': 49, 'Ag': 50, 'In': 51, 'Li': 52, 'Rh': 53, 'Nb': 54, 'Hf': 55, 'Cs': 56, 'Ru': 57, 'Au': 58, 'Sm': 59, 'Ta': 60, 'Pt': 61, 'Ir': 62, 'Be': 63, 'Ge': 64}
asqol dataset atom index in feature -> the number of times a given atom has been added to the dictionary:  {'Br': 536, 'C': 121558, 'N': 12695, 'O': 28055, 'Cl': 4129, 'Zn': 50, 'F': 1406, 'P': 480, 'S': 2758, 'Na': 739, 'Al': 37, 'Si': 125, 'Mo': 26, 'Ca': 60, 'W': 14, 'Pb': 24, 'B': 40, 'V': 15, 'Co': 30, 'Mg': 18, 'Bi': 7, 'Fe': 47, 'Ba': 18, 'K': 68, 'Ti': 13, 'Sn': 29, 'Cd': 8, 'I': 150, 'Re': 1, 'Sr': 12, 'H': 66, 'Cu': 31, 'Ni': 13, 'Lu': 4, 'Pr': 8, 'Te': 3, 'Ce': 7, 'Nd': 7, 'Gd': 5, 'Zr': 11, 'Mn': 19, 'As': 9, 'Hg': 7, 'Sb': 4, 'Cr': 24, 'Se': 13, 'La': 7, 'Dy': 3, 'Y': 7, 'Pd': 10, 'Ag': 6, 'In': 4, 'Li': 43, 'Rh': 7, 'Nb': 6, 'Hf': 2, 'Cs': 9, 'Ru': 3, 'Au': 3, 'Sm': 3, 'Ta': 1, 'Pt': 2, 'Ir': 1, 'Be': 2, 'Ge': 2}
asqol dataset bond index in feature -> the real bond index mapping:  {'NONE': 0, 'SINGLE': 1, 'DOUBLE': 2, 'AROMATIC': 3, 'TRIPLE': 4}
asqol dataset bond index in feature -> the number of times a given bond has been added to the dictionary:  {'NONE': 2166153.0, 'SINGLE': 97362, 'DOUBLE': 16688, 'AROMATIC': 61539, 'TRIPLE': 411}
```

asqol数据集目前还没有经过处理，需要编写脚本参考上面这个。它的特征里原typetypetypetype与与真实的原子序数和边类型的对应值。转化为和我们前面那两个数据集相统一的格式。

并且还要注意应该检查这三个数据集，确保他们的表示是一样的。就是说碳这个原子在三个数据集中应该使用同一个。ID来表示。那么单键在三个数数据集中也应该作为边上特征里的同一个ID来表示。