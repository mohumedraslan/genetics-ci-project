import os
import json
from docx import Document
from docx.shared import Inches
import matplotlib.pyplot as plt

RESULTS_DIR = 'results'
OUT_DOC = os.path.join(RESULTS_DIR, 'report.docx')

def load_results():
    summary_path = os.path.join(RESULTS_DIR, 'summary.json')
    if not os.path.exists(summary_path):
        # gather all jsons
        results = {}
        for fn in os.listdir(RESULTS_DIR):
            if fn.endswith('.json') and fn!='summary.json':
                parts = fn[:-5].split('_')
                if len(parts)>=2:
                    model, algo = parts[0], '_'.join(parts[1:])
                    with open(os.path.join(RESULTS_DIR, fn)) as f:
                        results.setdefault(model, {})[algo] = json.load(f)
        return results
    with open(summary_path) as f:
        return json.load(f)

def make_plots(results):
    # bar charts: test accuracy and runtime
    for model in results:
        names = list(results[model].keys())
        test_acc = [results[model][n].get('test_accuracy', 0) for n in names]
        times = [results[model][n].get('time', 0) for n in names]
        plt.figure(figsize=(8,4))
        plt.bar(names, test_acc)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Test accuracy')
        plt.tight_layout()
        f1 = os.path.join(RESULTS_DIR, f'{model}_test_acc.png')
        plt.savefig(f1); plt.close()

        plt.figure(figsize=(8,4))
        plt.bar(names, times)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Runtime (s)')
        plt.tight_layout()
        f2 = os.path.join(RESULTS_DIR, f'{model}_runtime.png')
        plt.savefig(f2); plt.close()
    return

def write_doc(results):
    doc = Document()
    doc.add_heading('Hyperparameter Optimization with Metaheuristics', level=1)
    doc.add_paragraph('This project optimizes hyperparameters for a simple Feedforward NN and a small CNN on MNIST using multiple metaheuristic algorithms. See results below. Note: to keep runtime reasonable, the experiment used a subset of the MNIST training set (10000 examples) and small training epochs for candidate evaluation; final retraining used 15 epochs as described in the report.')

    for model in results:
        doc.add_heading(model.upper(), level=2)
        table = doc.add_table(rows=1, cols=5)
        hdr = table.rows[0].cells
        hdr[0].text = 'Algorithm'
        hdr[1].text = 'Best val acc'
        hdr[2].text = 'Test acc'
        hdr[3].text = 'Runtime (s)'
        hdr[4].text = 'Best hyperparameters'
        for algo,res in results[model].items():
            row = table.add_row().cells
            row[0].text = algo
            row[1].text = str(round(res.get('best_fitness',0),4))
            row[2].text = str(round(res.get('test_accuracy',0),4))
            row[3].text = str(int(res.get('time',0)))
            row[4].text = json.dumps(res.get('best_hp', {}))
        # add plots
        acc_png = os.path.join(RESULTS_DIR, f'{model}_test_acc.png')
        rt_png = os.path.join(RESULTS_DIR, f'{model}_runtime.png')
        if os.path.exists(acc_png):
            doc.add_picture(acc_png, width=Inches(6))
        if os.path.exists(rt_png):
            doc.add_picture(rt_png, width=Inches(6))

    doc.add_heading('Notes and Simplifications', level=2)
    doc.add_paragraph('Some algorithms were implemented as simplified continuous population-based variants. For OBC-WOA, FCR, and FCGWO simple wrappers were used that call more established variants; this is noted to keep the project runnable while keeping the same experimental protocol across algorithms.')

    doc.add_heading('Hyperparameter ranges', level=2)
    doc.add_paragraph('- learning_rate: 1e-4 to 1e-1 (encoded as log10 in search)\n- batch_size: {32,64,128}\n- n_hidden_layers (NN): 1-3; hidden_units: 32-512; dropout: 0.0-0.5; optimizer: SGD or Adam\n- n_conv_layers (CNN): 1-3; filters_per_layer: 16-128; kernel_size: 3 or 5; dropout: 0.0-0.5; optimizer: SGD or Adam')

    doc.add_paragraph('Team:\n' + open('team.txt').read())
    doc.save(OUT_DOC)

def main():
    results = load_results()
    make_plots(results)
    write_doc(results)
    print('Report saved to', OUT_DOC)

if __name__ == '__main__':
    main()
