"""Independent test evaluation and artifact generation."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
from dataset import make_loaders, RESULTS_DIR, CLASS_NAMES
from predict import load_model
from gradcam import make_gradcam

ROOT = Path(__file__).parent

def plot_history(history, out):
    for metric, filename, title in (("accuracy", "accuracy_curve.png", "Training and validation accuracy"), ("loss", "loss_curve.png", "Training and validation loss")):
        fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(history[f"train_{metric}"], marker="o", label="Training"); ax.plot(history[f"val_{metric}"], marker="o", label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=title); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out / filename, dpi=150); plt.close(fig)

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, _, loader, _, _, test_ds = make_loaders(); model, device = load_model()
    ys, preds, probs, tensors = [], [], [], []; model.eval()
    with torch.no_grad():
        for x, y in loader:
            p = model(x.to(device)).softmax(1).cpu().numpy(); ys.extend(y.numpy().tolist()); preds.extend(p.argmax(1).tolist()); probs.extend(p[:,1].tolist()); tensors.extend(x)
    y, pred, prob = np.array(ys), np.array(preds), np.array(probs); cm = confusion_matrix(y, pred, labels=[0,1]); tn, fp, fn, tp = cm.ravel()
    metrics = {"test_size":len(y), "accuracy":accuracy_score(y,pred), "precision":precision_score(y,pred,zero_division=0), "recall_sensitivity":recall_score(y,pred,zero_division=0), "specificity":float(tn/(tn+fp)) if tn+fp else 0.0, "f1":f1_score(y,pred,zero_division=0), "roc_auc":roc_auc_score(y,prob), "confusion_matrix":cm.tolist(), "class_counts":{CLASS_NAMES[i]:int((y==i).sum()) for i in range(2)}}
    (RESULTS_DIR/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    report=classification_report(y,pred,target_names=CLASS_NAMES,digits=4,zero_division=0); (RESULTS_DIR/"classification_report.txt").write_text(report,encoding="utf-8")
    print(json.dumps(metrics,indent=2)); print(report)
    fig,ax=plt.subplots(figsize=(5,4)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax); ax.set(xlabel="Predicted",ylabel="Actual",title="Test confusion matrix"); fig.tight_layout(); fig.savefig(RESULTS_DIR/"confusion_matrix.png",dpi=160); plt.close(fig)
    fpr,tpr,_=roc_curve(y,prob); fig,ax=plt.subplots(figsize=(5,4)); ax.plot(fpr,tpr,label=f"AUC = {metrics['roc_auc']:.3f}"); ax.plot([0,1],[0,1],"--",color="gray"); ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Test ROC curve"); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS_DIR/"roc_curve.png",dpi=160); plt.close(fig)
    chosen=[]
    for correct in (True,False): chosen.extend([i for i in range(len(y)) if (pred[i]==y[i])==correct][:3])
    fig,axes=plt.subplots(2,max(1,len(chosen)),figsize=(3*max(1,len(chosen)),5),squeeze=False)
    for col,i in enumerate(chosen):
        axes[0,col].imshow(tensors[i][0],cmap="gray"); axes[0,col].set_title(f"Actual {CLASS_NAMES[y[i]]}\nPred {CLASS_NAMES[pred[i]]}"); axes[0,col].axis("off")
        axes[1,col].bar(CLASS_NAMES,[1-prob[i],prob[i]],color=["#6885a3","#168c88"]); axes[1,col].set_ylim(0,1); axes[1,col].set_title(f"{'Correct' if pred[i]==y[i] else 'Incorrect'} · {max(prob[i],1-prob[i]):.2f}")
    fig.tight_layout(); fig.savefig(RESULTS_DIR/"sample_predictions.png",dpi=150); plt.close(fig)
    ids=[]
    for cls in range(2): ids.extend([i for i,label in enumerate(y) if label==cls][:2])
    fig,axes=plt.subplots(len(ids),3,figsize=(9,3*len(ids)),squeeze=False)
    for row,i in enumerate(ids):
        x=tensors[i].unsqueeze(0).to(device); cam=make_gradcam(model,x,int(pred[i]),device)
        axes[row,0].imshow(tensors[i][0],cmap="gray"); axes[row,0].set_title(f"Original · {CLASS_NAMES[y[i]]}")
        axes[row,1].imshow(cam,cmap="jet"); axes[row,1].set_title("Grad-CAM")
        axes[row,2].imshow(tensors[i][0],cmap="gray"); axes[row,2].imshow(cam,cmap="jet",alpha=.42); axes[row,2].set_title(f"Predicted {CLASS_NAMES[pred[i]]} · {max(prob[i],1-prob[i]):.2f}")
        for ax in axes[row]: ax.axis("off")
    fig.tight_layout(); fig.savefig(RESULTS_DIR/"gradcam_examples.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(8,6))
    for idx,ax in enumerate(axes.flat):
        image,label=test_ds.base[idx]; ax.imshow(image,cmap="gray"); ax.set_title(CLASS_NAMES[int(np.asarray(label).reshape(-1)[0])]); ax.axis("off")
    fig.tight_layout(); fig.savefig(RESULTS_DIR/"dataset_samples.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); ax.bar(CLASS_NAMES,[int((y==i).sum()) for i in range(2)],color=["#6885a3","#168c88"]); ax.set(title="Test split class distribution",ylabel="Images"); fig.tight_layout(); fig.savefig(RESULTS_DIR/"class_distribution.png",dpi=150); plt.close(fig)

if __name__ == "__main__": main()
