"""Lab 02 - Smart Keyboard V1 (Streamlit UI avec Auto-complétion Interactive)
Lancer : streamlit run app.py
"""
import streamlit as st
from src.pipeline import NGramModel, InterpolatedModel, EOS, load_documents, backoff_top_k

st.set_page_config(page_title="Smart Keyboard V1", page_icon="⌨️")
st.title("⌨️ Clavier Prédictif Interactif")
st.caption("Suggestions du mot suivant avec auto-complétion interactive par clic.")

@st.cache_resource
def get_models():
    docs = load_documents()
    sentences = [s for d in docs.values() for s in d]
    tri = NGramModel(sentences, 3, 0.1)
    bi = NGramModel(sentences, 2, 0.1)
    uni = NGramModel(sentences, 1, 0.1)
    interp = InterpolatedModel(sentences, k=0.1)
    return {
        "Trigram (k=0.1)": tri,
        "Bigram (k=0.1)": bi,
        "Unigram (k=1.0)": uni,
        "Interpolated": interp
    }, (tri, bi, uni)

models_dict, (tri, bi, uni) = get_models()

# Initialisation de l'état pour le texte
if "user_text" not in st.session_state:
    st.session_state.user_text = "the happy girls"

# Champ de saisie utilisant value= au lieu de key= pour éviter les conflits
text = st.text_input("Tapez le début d'une phrase :", value=st.session_state.user_text)
st.session_state.user_text = text  # Synchronise si l'utilisateur tape manuellement

words = text.lower().replace(".", " . ").split()
unknown = [w for w in words if w not in uni.vocab]

if unknown:
    st.warning(f"Mots hors vocabulaire (traités comme <unk>) : {', '.join(unknown)}")
if not words:
    st.info("Tapez au moins un mot.")

# Sélection du modèle de prédiction
model_choice = st.selectbox(
    "Choisir le modèle de prédiction :",
    ["Back-off (Tri -> Bi -> Uni)", "Trigram (k=0.1)", "Bigram (k=0.1)", "Interpolated"]
)

if model_choice.startswith("Back-off"):
    suggestions, order = backoff_top_k(tri, bi, uni, words, 3)
    st.caption(f"Modèle de secours utilisé : **{order}**")
else:
    m = models_dict[model_choice]
    suggestions = m.top_k(words, 3)
    st.caption(f"Modèle actif : **{model_choice}**")

st.markdown("### Top-3 suggestions (Cliquez sur un bouton pour compléter) :")
cols = st.columns(3)
for col, (w, p) in zip(cols, suggestions):
    label = "🛑 (fin de phrase)" if w == EOS else w
    # On donne une clé unique (key=) à chaque bouton pour éviter les conflits d'ID Streamlit
    if col.button(f"{label}\n({p:.1%})", key=f"btn_{w}", use_container_width=True):
        actual_word = "" if w == EOS else w
        if actual_word:
            current = st.session_state.user_text.strip()
            st.session_state.user_text = f"{current} {actual_word}" if current else actual_word
            st.rerun()