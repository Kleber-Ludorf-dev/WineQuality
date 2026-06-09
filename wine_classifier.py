import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
from sklearn.utils import resample


# ─── CONFIGURAR CAMINHO DOS ARQUIVOS ──────────────────────────────────────────
# Obter o diretório onde o script está localizado
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)  # Mudar para o diretório do script

print("="*60)
print("CONFIGURAÇÃO")
print("="*60)
print(f"Diretório do script: {script_dir}")
print(f"Arquivos na pasta:")
for arquivo in os.listdir(script_dir):
    if arquivo.endswith('.csv'):
        print(f"  ✓ {arquivo}")

# Caminhos completos para os arquivos
caminho_red = os.path.join(script_dir, 'winequality-red.csv')
caminho_white = os.path.join(script_dir, 'winequality-white.csv')

# Verificar se os arquivos existem
if not os.path.exists(caminho_red):
    print(f"\n❌ ERRO: Arquivo não encontrado: {caminho_red}")
    print("Verifique se o arquivo 'winequality-red.csv' está na mesma pasta do script.")
    sys.exit(1)

if not os.path.exists(caminho_white):
    print(f"\n❌ ERRO: Arquivo não encontrado: {caminho_white}")
    print("Verifique se o arquivo 'winequality-white.csv' está na mesma pasta do script.")
    sys.exit(1)

print("\n✓ Arquivos encontrados com sucesso!")


# ─── CARREGAMENTO DOS DADOS ───────────────────────────────────────────────────
print("\n" + "="*60)
print("CARREGANDO DADOS")
print("="*60)

try:
    red = pd.read_csv(caminho_red, sep=';')
    white = pd.read_csv(caminho_white, sep=';')
    print(f"✓ Vinhos tintos: {len(red)} amostras")
    print(f"✓ Vinhos brancos: {len(white)} amostras")
except Exception as e:
    print(f"❌ Erro ao carregar: {e}")
    sys.exit(1)

df = pd.concat([red, white], ignore_index=True)
print(f"\n📊 Dataset completo: {df.shape[0]} amostras, {df.shape[1]} colunas")
print(f"\nDistribuição original das classes:")
print(df['quality'].value_counts().sort_index())

X = df.drop(columns=['quality'])
y = df['quality']

print("\n" + "="*60)
print("INICIANDO PIPELINE DE ML")
print("="*60)


# ─── 1. NORMALIZAÇÃO ──────────────────────────────────────────────────────────
print("\n1️⃣  Normalizando features...")
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
print("   ✓ Features normalizadas (média=0, desvio=1)")


# ─── 2. BALANCEAMENTO ─────────────────────────────────────────────────────────
print("\n2️⃣  Balanceando classes...")
df_bal = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
max_size = df_bal['quality'].value_counts().max()

partes = []
for classe, grupo in df_bal.groupby('quality'):
    if len(grupo) < max_size:
        grupo = resample(grupo, replace=True, n_samples=max_size, random_state=42)
    partes.append(grupo)

df_bal = pd.concat(partes).sample(frac=1, random_state=42).reset_index(drop=True)
X_bal = df_bal.drop(columns=['quality'])
y_bal = df_bal['quality']

print(f"   ✓ Classes balanceadas (todas com {max_size} amostras):")
for classe, count in df_bal['quality'].value_counts().sort_index().items():
    print(f"      Classe {classe}: {count} amostras")

# Split treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=0.2, random_state=42, stratify=y_bal)
print(f"\n   ✓ Divisão: Treino={len(X_train)} | Teste={len(X_test)} amostras")


# ─── 3. HIPERPARAMETRIZAÇÃO ───────────────────────────────────────────────────
print("\n3️⃣  Buscando melhores hiperparâmetros (GridSearchCV)...")
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

algoritmos = {
    'RandomForest': {
        'model': RandomForestClassifier(random_state=42, n_jobs=-1),
        'params': {'n_estimators': [100, 200], 'max_depth': [10, None]}
    },
    'GradientBoosting': {
        'model': GradientBoostingClassifier(random_state=42),
        'params': {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]}
    },
    'SVM': {
        'model': SVC(random_state=42),
        'params': {'C': [1, 10], 'kernel': ['rbf', 'linear'], 'gamma': ['scale']}
    }
}

melhores_modelos = {}
for nome, cfg in algoritmos.items():
    print(f"\n   🔍 {nome}...")
    gs = GridSearchCV(cfg['model'], cfg['params'], cv=cv, scoring='accuracy', n_jobs=-1)
    gs.fit(X_train, y_train)
    melhores_modelos[nome] = gs.best_estimator_
    print(f"      ✅ Melhor acurácia (validação): {gs.best_score_:.4f}")
    print(f"      📌 Parâmetros: {gs.best_params_}")


# ─── 4. TREINO E AVALIAÇÃO ────────────────────────────────────────────────────
print("\n4️⃣  Avaliando modelos no teste...")
resultados = {}
for nome, modelo in melhores_modelos.items():
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    resultados[nome] = {'acc': acc, 'f1': f1, 'y_pred': y_pred}
    print(f"\n   📊 {nome}:")
    print(f"      Acurácia: {acc:.4f}")
    print(f"      F1-score: {f1:.4f}")

# Melhor modelo
melhor_nome = max(resultados, key=lambda n: resultados[n]['acc'])
print(f"\n🏆 **MELHOR MODELO: {melhor_nome}** (acurácia={resultados[melhor_nome]['acc']:.4f})")


# ─── RELATÓRIO DETALHADO DO MELHOR MODELO ─────────────────────────────────────
print("\n" + "="*60)
print(f"RELATÓRIO COMPLETO - {melhor_nome}")
print("="*60)

# Classification report
print("\n📋 Classification Report (por classe):")
print(classification_report(y_test, resultados[melhor_nome]['y_pred']))

# Matriz de confusão
cm = confusion_matrix(y_test, resultados[melhor_nome]['y_pred'])
print("\n📊 Matriz de Confusão:")
print("     " + " ".join([f"{i:4d}" for i in sorted(y_test.unique())]))
for i, row in enumerate(cm):
    print(f"{sorted(y_test.unique())[i]:3d} {row}")

# Feature importance (se disponível)
if hasattr(melhores_modelos[melhor_nome], 'feature_importances_'):
    print("\n⭐ Top 5 Features mais importantes:")
    importancias = pd.Series(melhores_modelos[melhor_nome].feature_importances_, 
                              index=X.columns).sort_values(ascending=False)
    for i, (feat, imp) in enumerate(importancias.head(5).items(), 1):
        print(f"   {i}. {feat}: {imp:.4f}")


# ─── GRÁFICOS RESUMO ──────────────────────────────────────────────────────────
print("\n5️⃣  Gerando gráficos...")

# 1. Distribuição das classes
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
y.value_counts().sort_index().plot(kind='bar', ax=axes[0], color='steelblue', edgecolor='black')
axes[0].set_title('Distribuição Original', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Qualidade'); axes[0].set_ylabel('Quantidade')
axes[0].grid(axis='y', alpha=0.3)

y_bal.value_counts().sort_index().plot(kind='bar', ax=axes[1], color='darkorange', edgecolor='black')
axes[1].set_title('Distribuição Balanceada', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Qualidade'); axes[1].set_ylabel('Quantidade')
axes[1].grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'fig_distribuicao.png'), dpi=130, bbox_inches='tight')
plt.close()

# 2. Comparação de modelos
nomes = list(resultados.keys())
accs = [resultados[n]['acc'] for n in nomes]
f1s = [resultados[n]['f1'] for n in nomes]

x = np.arange(len(nomes))
fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - 0.2, accs, 0.35, label='Acurácia', color='steelblue')
bars2 = ax.bar(x + 0.2, f1s, 0.35, label='F1-score', color='darkorange')
ax.set_xticks(x)
ax.set_xticklabels(nomes, fontsize=11)
ax.set_ylim(0, 1)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Comparação de Modelos', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(axis='y', alpha=0.3)

# Adicionar valores nas barras
for i, (acc, f1) in enumerate(zip(accs, f1s)):
    ax.text(i - 0.2, acc + 0.01, f'{acc:.3f}', ha='center', fontsize=9, fontweight='bold')
    ax.text(i + 0.2, f1 + 0.01, f'{f1:.3f}', ha='center', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'fig_comparacao.png'), dpi=130, bbox_inches='tight')
plt.close()

# 3. Matriz de confusão do melhor modelo
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=sorted(y_test.unique()), 
            yticklabels=sorted(y_test.unique()),
            square=True)
plt.title(f'Matriz de Confusão - {melhor_nome}', fontsize=14, fontweight='bold')
plt.xlabel('Predito', fontsize=12)
plt.ylabel('Real', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'fig_matriz_confusao.png'), dpi=130, bbox_inches='tight')
plt.close()

print("   ✅ Gráficos salvos:")
print(f"      - {os.path.join(script_dir, 'fig_distribuicao.png')}")
print(f"      - {os.path.join(script_dir, 'fig_comparacao.png')}")
print(f"      - {os.path.join(script_dir, 'fig_matriz_confusao.png')}")


# ─── RESUMO FINAL ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("✅ PIPELINE CONCLUÍDO COM SUCESSO!")
print("="*60)
print(f"""
📌 RESUMO DOS RESULTADOS:

✅ Melhor modelo: {melhor_nome}
   - Acurácia: {resultados[melhor_nome]['acc']:.4f} ({resultados[melhor_nome]['acc']*100:.2f}%)
   - F1-score ponderado: {resultados[melhor_nome]['f1']:.4f}
""")