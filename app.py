import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd

# Configuração da página
st.set_page_config(page_title="Comparador de Textos", page_icon="🔍", layout="wide")

# Título do app
st.title("🔍 Comparador de Similaridade Semântica")
st.markdown("Escolha entre comparar com 17 ODS pré-definidas ou fazer uma comparação livre!")

# Carregar o modelo com cache
@st.cache_resource
def load_model():
    """Carrega o modelo de embeddings"""
    try:
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        return model
    except Exception as e:
        st.error(f"Erro ao carregar modelo: {e}")
        return None

# Lista de 17 textos pré-definidos
@st.cache_data
def get_textos_base():
    """Retorna os 17 textos pré-definidos"""
    textos_base = {
        '1 - Erradicação da pobreza': "Erradicação da pobreza. Combate à pobreza extrema. Proteção social para populações vulneráveis. Acesso a recursos básicos como alimentação, moradia e serviços essenciais. Programas de transferência de renda e inclusão socioeconômica.",
                
        '2 - Fome zero e agricultura sustentável': "Fome zero e agricultura sustentável. Segurança alimentar e nutricional. Combate à desnutrição infantil. Apoio à agricultura familiar. Produção de alimentos sustentável. Acesso universal a alimentos nutritivos e suficientes.",
        
        '3 - Saúde e bem-estar': "Saúde e bem-estar. Cobertura universal de saúde. Redução da mortalidade infantil e materna. Combate a epidemias e doenças transmissíveis. Pesquisa e desenvolvimento em saúde. Acesso a medicamentos e vacinas. Saúde mental e bem-estar.",
                
        '4 - Educação de qualidade': "Educação de qualidade. Ensino inclusivo e equitativo. Alfabetização universal. Educação técnica e superior acessível. Formação de professores. Ambientes de aprendizagem seguros e inclusivos. Educação para o desenvolvimento sustentável.",
        
        '5 - Igualdade de gênero': "Igualdade de gênero. Empoderamento de mulheres e meninas. Fim de todas as formas de discriminação e violência de gênero. Participação feminina na liderança e tomada de decisão. Saúde sexual e reprodutiva. Direitos iguais a recursos econômicos.",
        
        '6 - Água potável e saneamento': "Água potável e saneamento. Acesso universal à água segura e acessível. Saneamento básico e higiene adequados. Gestão sustentável dos recursos hídricos. Qualidade da água e tratamento de efluentes. Proteção de ecossistemas relacionados à água.",
        
        '7 - Energia limpa e acessível': "Energia limpa e acessível. Acesso universal à energia elétrica. Energias renováveis (solar, eólica, hidrelétrica). Eficiência energética. Tecnologias de energia limpa. Cooperação internacional em infraestrutura energética.",
        
        '8 - Trabalho decente e crescimento econômico': "Trabalho decente e crescimento econômico. Emprego pleno e produtivo. Trabalho digno com direitos trabalhistas. Erradicação do trabalho escravo e infantil. Empreendedorismo e inovação. Formalização de micro e pequenas empresas. Turismo sustentável.",
        
        '9 - Indústria, inovação e infraestrutura': "Indústria, inovação e infraestrutura. Desenvolvimento de infraestrutura resiliente. Industrialização inclusiva e sustentável. Inovação tecnológica e pesquisa. Acesso a tecnologias de informação e comunicação. Modernização de indústrias para sustentabilidade.",
        
        '10 - Redução das desigualdades': "Redução das desigualdades. Inclusão social, econômica e política de todos. Eliminação de leis e práticas discriminatórias. Adoção de políticas fiscais e salariais mais igualitárias. Migração segura e ordenada. Empoderamento de grupos marginalizados.",
        
        '11 - Cidades e comunidades sustentáveis': "Cidades e comunidades sustentáveis. Urbanização inclusiva e sustentável. Acesso a habitação segura e adequada. Transporte público acessível e sustentável. Preservação do patrimônio cultural e natural. Resiliência a desastres naturais. Gestão de resíduos.",
        
        '12 - Consumo e produção responsáveis': "Consumo e produção responsáveis. Gestão sustentável de recursos naturais. Redução do desperdício de alimentos. Manejo ecologicamente correto de resíduos químicos. Práticas sustentáveis em empresas. Educação para estilos de vida sustentáveis. Compras públicas sustentáveis.",
        
        '13 - Ação contra a mudança global do clima': "Ação contra a mudança global do clima. Mitigação das mudanças climáticas. Adaptação aos impactos climáticos. Educação e conscientização sobre mudanças climáticas. Redução de emissões de gases de efeito estufa. Políticas e planejamento climático.",
        
        '14 - Vida na água': "Vida na água. Conservação e uso sustentável dos oceanos e mares. Redução da poluição marinha. Proteção de ecossistemas costeiros e marinhos. Pesca sustentável. Acordos internacionais para saúde dos oceanos. Pesquisa e tecnologia marinha.",
        
        '15 - Vida terrestre': "Vida terrestre. Conservação de ecossistemas terrestres. Gestão sustentável de florestas. Combate à desertificação e degradação do solo. Proteção da biodiversidade. Tráfico de espécies protegidas. Restauração de habitats naturais. Controle de espécies invasoras.",
        
        '16 - Paz, justiça e instituições eficazes': "Paz, justiça e instituições eficazes. Redução da violência e das taxas de mortalidade. Combate ao crime organizado e tráfico. Instituições transparentes e accountable. Acesso à justiça para todos. Proteção de direitos fundamentais. Tomada de decisão participativa.",
        
        '17 - Parcerias e meios de implementação': "Parcerias e meios de implementação. Cooperação internacional para o desenvolvimento sustentável. Compartilhamento de tecnologia e conhecimento. Comércio justo e inclusivo. Coerência de políticas institucionais. Parcerias multissetoriais. Dados e monitoramento de metas."
    }
    return textos_base

# Abas para escolher o modo de comparação
tab1, tab2 = st.tabs(["📊 Comparar com 17 ODS", "🆚 Comparação Livre"])

with tab1:
    st.header("Comparação com ODS")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Seu Texto")
        texto_usuario = st.text_area(
            "Digite o texto para comparar:",
            value="Definição, fluxo de água nos solos, estruturas de contenção, barragens, análise de estabilidade de taludes, geossintéticos, melhoria do solo, solo reforçado, casos de obras, desenvolvimento de projeto.",
            height=150,
            key="texto_usuario_tab1"
        )
    
    with col2:
        st.subheader("📋 ODS (17)")
        textos_base = get_textos_base()
        
        # Mostra as categorias em um expander para não ocupar muito espaço
        with st.expander("Ver todas as ODS"):
            df_categorias = pd.DataFrame({
                "ODS": list(textos_base.keys()),
                "Descrição": list(textos_base.values())
            })
            st.dataframe(df_categorias, use_container_width=True)
    
    # Botão para calcular com categorias
    if st.button("🔬 Calcular Similaridades", key="btn_categorias", type="primary", use_container_width=True):
        if texto_usuario:
            with st.spinner("🔄 Calculando similaridades com as 17 ODS..."):
                model = load_model()
                
                if model:
                    try:
                        # Prepara todos os textos para embedding
                        todos_textos = [texto_usuario] + list(textos_base.values())
                        
                        # Gera embeddings
                        embeddings = model.encode(todos_textos, show_progress_bar=True)
                        
                        # Separa embedding do usuário e dos textos base
                        emb_usuario = embeddings[0].reshape(1, -1)
                        emb_base = embeddings[1:]
                        
                        # Calcula similaridades
                        similaridades = cosine_similarity(emb_usuario, emb_base)[0]
                        
                        # Converte para float Python e calcula porcentagens
                        similaridades = [float(sim) * 100 for sim in similaridades]
                        
                        # Cria DataFrame com resultados
                        resultados = pd.DataFrame({
                            "ODS": list(textos_base.keys()),
                            "Similaridade (%)": similaridades,
                            "Descrição": list(textos_base.values())
                        })
                        
                        # Ordena por similaridade
                        resultados = resultados.sort_values("Similaridade (%)", ascending=False).reset_index(drop=True)
                        
                        # Mostra resultados
                        st.markdown("---")
                        st.subheader("📊 Ranking de Similaridade")
                        
                        # Top 3
                        st.markdown("### 🏆 Top 3 Mais Similares")
                        cols_top = st.columns(3)
                        for i, (idx, row) in enumerate(resultados.head(3).iterrows()):
                            with cols_top[i]:
                                st.metric(
                                    label=f"{i+1}º - {row['ODS']}",
                                    value=f"{row['Similaridade (%)']:.1f}%"
                                )
                        
                        # Tabela completa
                        with st.expander("Ver ranking completo"):
                            st.dataframe(
                                resultados.style.format({"Similaridade (%)": "{:.2f}%"}),
                                use_container_width=True
                            )
                        
                        # Recomendação
                        melhor = resultados.iloc[0]
                        st.success(f"✨ **ODS mais similar:** {melhor['ODS']} com {melhor['Similaridade (%)']:.2f}%")
                        
                    except Exception as e:
                        st.error(f"Erro no processamento: {e}")
        else:
            st.warning("⚠️ Digite um texto para comparar")

with tab2:
    st.header("Comparação Livre (Texto vs Texto)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        texto1 = st.text_area(
            "📝 Texto 1",
            value="O gato está dormindo no sofá.",
            height=150,
            key="texto1_livre"
        )
    
    with col2:
        texto2 = st.text_area(
            "📝 Texto 2", 
            value="Um felino descansa no móvel da sala.",
            height=150,
            key="texto2_livre"
        )
    
    # Botão para comparação livre
    if st.button("🔬 Comparar Textos", key="btn_livre", type="primary", use_container_width=True):
        if texto1 and texto2:
            with st.spinner("🔄 Calculando similaridade..."):
                model = load_model()
                
                if model:
                    try:
                        # Gera embeddings
                        textos = [texto1, texto2]
                        embeddings = model.encode(textos, show_progress_bar=False)
                        
                        # Calcula similaridade
                        similaridade_array = cosine_similarity([embeddings[0]], [embeddings[1]])
                        similaridade = float(similaridade_array[0][0])
                        similaridade_percent = similaridade * 100
                        
                        # Mostra resultado
                        st.markdown("---")
                        st.subheader("📊 Resultado da Comparação")
                        
                        # Layout do resultado
                        col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
                        
                        with col_res2:
                            # Métrica principal
                            st.metric(
                                label="Similaridade Semântica",
                                value=f"{similaridade_percent:.2f}%"
                            )
                            
                            # Barra de progresso
                            st.progress(similaridade)
                            
                            # Interpretação
                            if similaridade_percent > 75:
                                st.success("✅ Os textos são muito similares semanticamente!")
                                st.markdown("Provavelmente tratam do mesmo assunto com palavras diferentes.")
                            elif similaridade_percent > 50:
                                st.info("📊 Os textos têm similaridade moderada.")
                                st.markdown("Compartilham alguns conceitos, mas têm diferenças significativas.")
                            elif similaridade_percent > 25:
                                st.warning("⚠️ Os textos são pouco similares.")
                                st.markdown("Abordam temas diferentes ou com perspectivas muito distintas.")
                            else:
                                st.error("❌ Os textos são muito diferentes.")
                                st.markdown("Tratam de assuntos completamente diferentes.")
                        
                        # Mostra os textos lado a lado para referência
                        st.markdown("---")
                        st.markdown("### 📝 Textos Comparados")
                        col_ref1, col_ref2 = st.columns(2)
                        with col_ref1:
                            st.info(f"**Texto 1:** {texto1}")
                        with col_ref2:
                            st.info(f"**Texto 2:** {texto2}")
                            
                    except Exception as e:
                        st.error(f"Erro no processamento: {e}")
        else:
            st.warning("⚠️ Preencha ambos os textos para comparar")

# Informações sobre o modelo
with st.sidebar:
    st.image("https://streamlit.io/images/brand/streamlit-logo-secondary-colormark-darktext.png", width=200)
    st.markdown("## ℹ️ Sobre o App")
    st.markdown("""
    **Duas modalidades de comparação:**
    
    1. **📊 17 ODS:** Compare seu texto com 17 temas pré-definidos e veja um ranking
    
    2. **🆚 Comparação Livre:** Compare dois textos quaisquer livremente
    
    **Modelo utilizado:**
    `paraphrase-multilingual-MiniLM-L12-v2`
    
    *Otimizado para múltiplos idiomas, incluindo português*
    """)
    
    st.markdown("---")
    st.markdown("### 🎯 Dica")
    st.info("Use a **Comparação Livre** para testes rápidos e as **17 ODS** para classificação automática!")

# Rodapé
st.markdown("---")
st.markdown("Feito com ❤️ usando Streamlit + Sentence Transformers | Modo Híbrido")