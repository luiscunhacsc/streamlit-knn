# app_knn_streamlit.py
# ------------------------------------------------------------
# 🌟 KNN Interativo com Streamlit (versão pedagógica em PT-PT)
# Autor: ChatGPT
# Objetivo: Explicar KNN de forma simples e visual para alunos
# Como executar: > streamlit run app_knn_streamlit.py
# ------------------------------------------------------------

# 1) IMPORTAÇÕES
import numpy as np                     # Números e arrays
import pandas as pd                    # Tabelas de dados
import matplotlib.pyplot as plt        # Gráficos
from sklearn import datasets           # Conjuntos de dados prontos
from sklearn.model_selection import train_test_split  # Separar treino/teste
from sklearn.preprocessing import StandardScaler      # Normalização
from sklearn.neighbors import KNeighborsClassifier    # O nosso KNN
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report  # Métricas
import streamlit as st                 # Interface web interativa
import plotly.express as px            # Tabelas/gráficos bonitos (opcional)

# 2) CONFIGURAÇÃO INICIAL DA PÁGINA
st.set_page_config(page_title="KNN Interativo • Streamlit", page_icon="🤖", layout="wide")

# 3) TÍTULO E INTRODUÇÃO
st.title("🤖 KNN Interativo — Classificação com Streamlit")
st.markdown("""
**Objetivo:** Explorar, passo a passo, como o algoritmo **k-Nearest Neighbors (KNN)** classifica exemplos com base nos **vizinhos mais próximos**.  
Vamos ajustar **k**, escolher **métrica de distância**, **normalizar** ou não, visualizar **fronteiras de decisão** e ver **métricas** de desempenho.  
Boa viagem! 🚀
""")

# 4) BARRA LATERAL — CONTROLOS PRINCIPAIS
st.sidebar.header("⚙️ Controlo do Experimento")

# 4.1) Escolha do dataset (incluir datasets populares do sklearn)
dataset_name = st.sidebar.selectbox(
    "Escolhe o conjunto de dados",
    ["Iris (3 classes)", "Wine (3 classes)", "Breast Cancer (2 classes)", "Digits (10 classes)"]
)

# 4.2) Permitir upload de CSV do utilizador (opcional)
st.sidebar.markdown("**Ou carrega um CSV próprio** (a última coluna será a classe):")
user_file = st.sidebar.file_uploader("Carregar CSV", type=["csv"])

# 4.3) Parâmetros do modelo KNN
k = st.sidebar.slider("Número de vizinhos (k)", min_value=1, max_value=25, value=5, step=1)
metric = st.sidebar.selectbox("Métrica de distância", ["minkowski", "euclidean", "manhattan", "chebyshev"])
weights = st.sidebar.selectbox("Ponderação dos vizinhos", ["uniform", "distance"])

# 4.4) Pré-processamento e divisão
test_size = st.sidebar.slider("Proporção para Teste", min_value=0.1, max_value=0.5, value=0.3, step=0.05)
do_scale = st.sidebar.checkbox("🔧 Normalizar (StandardScaler)", value=True)
random_state = st.sidebar.number_input("Random State (reprodutibilidade)", min_value=0, value=42, step=1)

# 4.5) Visualização
st.sidebar.header("🎨 Visualização")
viz_mode = st.sidebar.radio(
    "Como queres ver as fronteiras de decisão?",
    ["Escolher 2 features", "PCA (reduz para 2D automaticamente)"]
)

# 5) CARREGAR DADOS
def load_builtin_dataset(name):
    """Carrega um dataset do sklearn e devolve (X, y, feature_names, target_names)."""
    if name.startswith("Iris"):
        data = datasets.load_iris()
    elif name.startswith("Wine"):
        data = datasets.load_wine()
    elif name.startswith("Breast Cancer"):
        data = datasets.load_breast_cancer()
    else:  # Digits
        data = datasets.load_digits()
    X = data.data
    y = data.target
    feature_names = [f"f{i}" for i in range(X.shape[1])] if not hasattr(data, "feature_names") else list(data.feature_names)
    target_names = [str(c) for c in np.unique(y)] if not hasattr(data, "target_names") else list(data.target_names)
    return X, y, feature_names, target_names

def load_user_csv(uploaded_file):
    """Lê CSV do utilizador. Assume que a ÚLTIMA coluna é a classe."""
    df = pd.read_csv(uploaded_file)
    # Verificações simples
    if df.shape[1] < 2:
        st.error("O CSV precisa de pelo menos 2 colunas (features + target).")
        st.stop()
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    feature_names = list(df.columns[:-1])
    target_names = [str(c) for c in np.unique(y)]
    return X, y, feature_names, target_names, df

if user_file is not None:
    X, y, feature_names, target_names, df_user = load_user_csv(user_file)
    st.success(f"CSV carregado com sucesso! Formato: {df_user.shape[0]} linhas × {df_user.shape[1]} colunas")
else:
    X, y, feature_names, target_names = load_builtin_dataset(dataset_name)
    df_user = None

# 6) SELEÇÃO DE FEATURES PARA VISUALIZAÇÃO 2D
from sklearn.decomposition import PCA  # Import aqui para clareza
use_pca = viz_mode == "PCA (reduz para 2D automaticamente)"

if not use_pca:
    # Escolher manualmente duas features (quando possível)
    if len(feature_names) >= 2:
        f1 = st.selectbox("Feature para eixo X", feature_names, index=0)
        f2 = st.selectbox("Feature para eixo Y", feature_names, index=min(1, len(feature_names)-1))
        f1_idx, f2_idx = feature_names.index(f1), feature_names.index(f2)
        X_vis = X[:, [f1_idx, f2_idx]]
        vis_names = [f1, f2]
    else:
        st.warning("Este dataset tem menos de 2 features. Vamos usar PCA para 2D.")
        use_pca = True

if use_pca:
    pca = PCA(n_components=2, random_state=random_state)
    X_vis = pca.fit_transform(X)
    vis_names = ["PC1", "PC2"]

# 7) DIVISÃO TREINO/TESTE
X_train, X_test, y_train, y_test, Xvis_train, Xvis_test = train_test_split(
    X, y, X_vis, test_size=test_size, random_state=random_state, stratify=y
)

# 8) ESCALONAMENTO (opcional)
if do_scale:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    # ⚠️ Nota: para a visualização 2D, usamos apenas Xvis_* (já recortadas ou PCA); não escalamos aqui
    # para manter a interpretação visual alinhada com os eixos escolhidos.
    scaled_note = "com normalização"
else:
    scaled_note = "sem normalização"

# 9) TREINAR O MODELO KNN
knn = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
knn.fit(X_train, y_train)

# 10) AVALIAÇÃO
y_pred = knn.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# 11) LAYOUT DE COLUNAS
left, right = st.columns([3, 2])

# 12) GRÁFICO: Fronteiras de decisão em 2D
with left:
    st.subheader("🗺️ Fronteiras de decisão (2D)")
    st.caption("Dica: As fronteiras podem ficar irregulares para k pequeno; aumentar k suaviza.")
    # Construir uma grelha no espaço 2D das features escolhidas
    x_min, x_max = Xvis_train[:, 0].min() - 0.5, Xvis_train[:, 0].max() + 0.5
    y_min, y_max = Xvis_train[:, 1].min() - 0.5, Xvis_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    
    # Precisamos de um classificador que trabalhe neste espaço 2D para desenhar a fronteira.
    # Estratégia: Treinar outro KNN **apenas** nas 2D (Xvis_train).
    knn2d = KNeighborsClassifier(n_neighbors=k, metric="minkowski" if metric == "minkowski" else metric, weights=weights)
    knn2d.fit(Xvis_train, y_train)
    Z = knn2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    # Desenhar com Matplotlib (Streamlit lida bem com plt)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    # Mapa de decisão
    ax.contourf(xx, yy, Z, alpha=0.2)
    # Pontos de treino
    scatter = ax.scatter(Xvis_train[:, 0], Xvis_train[:, 1], c=y_train, edgecolor="k", s=40, alpha=0.8, label="Treino")
    # Pontos de teste
    ax.scatter(Xvis_test[:, 0], Xvis_test[:, 1], c=y_test, marker="^", s=60, alpha=0.8, label="Teste")
    ax.set_xlabel(vis_names[0])
    ax.set_ylabel(vis_names[1])
    ax.set_title(f"Fronteira de decisão (k={k}, {weights}, {scaled_note})")
    ax.legend(loc="best")
    st.pyplot(fig)

# 13) MÉTRICAS E CONFUSION MATRIX
with right:
    st.subheader("📊 Métricas")
    st.metric(label="Acurácia no Teste", value=f"{acc:.3f}")
    st.caption("Acurácia = proporção de previsões corretas no conjunto de teste.")

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred, labels=np.unique(y))
    cm_df = pd.DataFrame(cm, index=[f"Verdade: {c}" for c in np.unique(y)], columns=[f"Previsto: {c}" for c in np.unique(y)])

    st.write("**Matriz de Confusão**")
    st.dataframe(cm_df, use_container_width=True)

    # Relatório de classificação (precision/recall/f1)
    st.write("**Relatório de Classificação**")
    report_text = classification_report(y_test, y_pred, zero_division=0)
    st.code(report_text, language="text")

# 14) TABELA DOS DADOS (opcional, útil para explorar)
with st.expander("👀 Ver dados (primeiras linhas)"):
    if df_user is not None:
        st.dataframe(df_user.head())
    else:
        df = pd.DataFrame(X, columns=feature_names)
        df["target"] = y
        st.dataframe(df.head())

# 15) PREVISÃO INTERATIVA DE UM NOVO PONTO
st.subheader("🔮 Faz uma previsão manual")
st.caption("Preenche valores para duas features (as que definem o gráfico 2D).")

# Determinar os limites/estatísticas para construir sliders amigáveis
x1_min, x1_max = float(np.percentile(X_vis[:, 0], 1)), float(np.percentile(X_vis[:, 0], 99))
x2_min, x2_max = float(np.percentile(X_vis[:, 1], 1)), float(np.percentile(X_vis[:, 1], 99))

colA, colB = st.columns(2)
with colA:
    x1 = st.slider(f"{vis_names[0]}", min_value=x1_min, max_value=x1_max, value=float(np.median(X_vis[:, 0])))
with colB:
    x2 = st.slider(f"{vis_names[1]}", min_value=x2_min, max_value=x2_max, value=float(np.median(X_vis[:, 1])))

# Usar o classificador 2D para prever a classe deste ponto manual
manual_pred = knn2d.predict(np.array([[x1, x2]]))[0]
st.success(f"Classe prevista para o ponto ({vis_names[0]}={x1:.2f}, {vis_names[1]}={x2:.2f}) ➜ **{manual_pred}**")

st.caption("Nota: esta previsão usa apenas as 2 dimensões da visualização (2D). O modelo 'principal' foi treinado com todas as features.")

# 16) AJUDA RÁPIDA (pedagógica)
with st.expander("❓ Como funciona o KNN, de forma simples?"):
    st.markdown("""
- **Ideia base:** Para classificar um novo exemplo, o KNN procura os **k exemplos mais próximos** no conjunto de treino e vota pela classe mais frequente (ou ponderada pela distância).
- **k pequeno:** Modelo muito sensível ao ruído (fronteiras irregulares).  
- **k grande:** Modelo mais **suave** (fronteiras mais lisas), mas pode **misturar** classes.
- **Normalizar:** Importante quando as escalas das features são muito diferentes — evita que uma única feature domine a distância.
- **Métricas:**  
  - *Euclidean/Minkowski (p=2)* ➜ distância “em linha reta”;  
  - *Manhattan (p=1)* ➜ distância por “quarteirões”;  
  - *Chebyshev* ➜ distância do maior deslocamento em qualquer eixo.
""")

st.markdown("---")
st.markdown("Feito com ❤️ para fins didáticos. Dica: experimenta diferentes **k**, **métricas** e **normalização** para ver o efeito nas fronteiras!")
