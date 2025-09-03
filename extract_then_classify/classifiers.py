from sklearn import svm, RandomForestClassifier, LogisticRegression


class Classifier():
    def __init__(self):
        pass
    
    def train(self, X, y):
        pass

    def predict(self, X):
        pass

    def evaluate(self, X, y):
        pass


class SVM(Classifier):
    def __init__(self):
        super().__init__()
        self.model = svm.SVC()


class RandomForest(Classifier):
    def __init__(self):
        super().__init__()
        self.model = RandomForestClassifier()


class LogisticRegressionModel(Classifier):
    def __init__(self):
        super().__init__()
        self.model = LogisticRegression()
