from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 加载数据
iris = load_iris()
X = iris.data
y = iris.target

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 建立逻辑回归模型
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)

# 分类报告
print("=== 分类报告 ===")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
from sklearn.metrics import confusion_matrix

# 打印混淆矩阵
cm = confusion_matrix(y_test, y_pred)
print("=== 混淆矩阵 ===")
print(cm)
print("第二次修改")
print("这是 master 分支的版本")
print("这是 dev 分支的版本")
print("这是 master + dev 的合并版本")
