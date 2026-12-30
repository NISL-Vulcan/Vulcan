import torch
from sklearn.svm import SVC as CPU_SVC

class SVM:

    def __init__(self, device='cpu', kernel='linear', C=1.0):
        self.device = device

        if self.device == 'cuda':
            try:
                from cuml.svm import SVC as GPU_SVC
            except ImportError as exc:
                raise ImportError(
                    "GPU SVM needs RAPIDS cuML: https://docs.rapids.ai"
                ) from exc
            self.model = GPU_SVC(kernel=kernel, C=C)
        else:
            self.model = CPU_SVC(kernel=kernel, C=C)

    def fit(self, X, y):
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
        if isinstance(y, torch.Tensor):
            y = y.cpu().numpy()

        if self.device == 'cuda':
            X = torch.tensor(X).cuda().contiguous()
            y = torch.tensor(y).cuda().contiguous()
        
        self.model.fit(X, y)

    def predict(self, X):
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
        if self.device == 'cuda':
            X = torch.tensor(X).cuda().contiguous()

        preds = self.model.predict(X)
        return torch.tensor(preds).to(self.device)

    def evaluate(self, X, y_true):
        y_pred = self.predict(X)
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()

        from sklearn.metrics import accuracy_score
        return accuracy_score(y_true, y_pred.cpu().numpy())
if __name__ == "__main__":
    # Example
    X_train = torch.rand((100, 30))
    y_train = (X_train.sum(dim=1) > 15).long()
    X_test = torch.rand((20, 30))
    y_test = (X_test.sum(dim=1) > 15).long()

    # Use CPU model
    svm_cpu = SVM(device='cpu')
    svm_cpu.fit(X_train, y_train)
    accuracy_cpu = svm_cpu.evaluate(X_test, y_test)
    print(f"CPU Accuracy: {accuracy_cpu:.4f}")

    # Use GPU model (if available)
    if torch.cuda.is_available():
        svm_gpu = SVM(device='cuda')
        svm_gpu.fit(X_train, y_train)
        accuracy_gpu = svm_gpu.evaluate(X_test, y_test)
        print(f"GPU Accuracy: {accuracy_gpu:.4f}")
