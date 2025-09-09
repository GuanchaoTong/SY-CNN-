models = ['CNN','ResNet18','ResNet50','VGG11','VGG16']

backends = ['NB','RF','SVM', 'xgb']

from multiprocessing import Process
import os
import glob
import pandas as pd
import re

def run_model_original(model):
    os.system(f"python original/test_{model}_orig.py")

def run_model_backend(model, backend):
    os.system(f"python {backend}/test_{model}_{backend}.py")

def train_original_model():
    processes = []
    for model in models:
        p = Process(target=run_model_original, args=(model,))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

def train_backend(backend):
    processes = []
    for model in models:
        p = Process(target=run_model_backend, args=(model, backend))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

def sumup_results(test_name):
    result_files = glob.glob("/home/tg1/results/*.txt")
    
    results_by_n = {}
    
    for file in result_files:
        filename = os.path.basename(file)
        parts = filename.split("_")
        model = parts[0]  
        backend = parts[1]  
        n = re.search(r'n=([\d.]+)', filename).group(1)  
        test = filename.split("_")[-1].split(".")[0]
        if test!=test_name:
            continue

        with open(file, 'r') as f:
            content = f.read().strip()
            accuracy,tpr,fpr,tn,fp,fn,tp = map(float, content.split(" "))
            
            if n not in results_by_n:
                results_by_n[n] = []
            
            print(model+'+'+backend)
            results_by_n[n].append({
                'model': model+'+'+backend,
                'accuracy': accuracy,
                'TPR': tpr,
                'FPR': fpr,
                'tn': tn,
                'fp': fp,
                'fn': fn,
                'tp': tp
            })
    
    for n, results in results_by_n.items():
        df = pd.DataFrame(results)
        df = df[['model', 'accuracy', 'TPR', 'FPR', 'tn', 'fp', 'fn', 'tp']]  
        
        model_order = [
            'CNN+original', 'CNN+NB','CNN+xgb', 'CNN+RF', 'CNN+SVM', 
            'ResNet18+original', 'ResNet18+NB','ResNet18+xgb', 'ResNet18+RF', 'ResNet18+SVM', 
            'ResNet50+original', 'ResNet50+NB','ResNet50+xgb', 'ResNet50+RF', 'ResNet50+SVM', 
            'VGG11+original', 'VGG11+NB','VGG11+xgb', 'VGG11+RF', 'VGG11+SVM',
            'VGG16+original', 'VGG16+NB','VGG16+xgb', 'VGG16+RF', 'VGG16+SVM'
        ]

        df['model'] = pd.Categorical(df['model'], categories=model_order, ordered=True)
        df = df.sort_values('model')
        
        df.to_csv(f'results_n={n}_{test_name}.csv', index=False)

train_original_model()
train_backend('NB')
train_backend('RF')
train_backend('SVM')
train_backend('xgb')
sumup_results('Validation')
sumup_results('Test')

