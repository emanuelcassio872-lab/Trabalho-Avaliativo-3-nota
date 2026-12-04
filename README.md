# Assistente de Estudos com RAG

Projeto individual da disciplina **Projeto de Banco de Dados**. A aplicação permite enviar arquivos PDF ou TXT, separar o conteúdo em trechos, gerar embeddings com Ollama, armazenar os vetores no ChromaDB e fazer perguntas em linguagem natural. Na resposta, o modelo recebe somente os trechos encontrados pela busca vetorial e a interface mostra os textos recuperados.

## Como o fluxo RAG funciona

1. O texto dos arquivos é extraído e separado em trechos com sobreposição.
2. O endpoint de embeddings do Ollama transforma os trechos em vetores numéricos.
3. O ChromaDB persiste os vetores, textos e metadados localmente.
4. A pergunta também vira um embedding; o ChromaDB encontra os trechos mais próximos por similaridade de cosseno.
5. Os trechos recuperados são enviados como contexto ao modelo de chat do Ollama.
6. A aplicação exibe a resposta e os trechos usados como fontes.

## Tecnologias

- Python
- Streamlit (interface)
- ChromaDB (banco vetorial persistente)
- Ollama (embeddings e modelo de linguagem locais)
- pypdf (extração de texto de PDF)

## Requisitos

- Python 3.10 ou superior
- [Ollama instalado](https://ollama.com/download)
- Espaço em disco e memória para os modelos locais

## Instalação e execução

Abra o terminal na pasta do projeto e execute:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull embeddinggemma
ollama pull qwen2.5:3b
streamlit run app.py
```

O navegador abrirá a aplicação. Envie um PDF ou TXT pelo painel lateral, clique em **Processar documentos** e depois faça uma pergunta no campo de chat. O Ollama deve permanecer aberto durante o uso.

Se o PowerShell bloquear a ativação do ambiente virtual, execute os comandos de instalação em um terminal que permita ativar o `.venv`, ou use `\.venv\Scripts\python.exe -m pip install -r requirements.txt` e `\.venv\Scripts\streamlit.exe run app.py`.

## Configuração opcional

As variáveis abaixo permitem mudar os modelos ou o endereço do servidor Ollama:

```powershell
$env:OLLAMA_URL="http://localhost:11434"
$env:EMBED_MODEL="embeddinggemma"
$env:CHAT_MODEL="qwen2.5:3b"
```

## Estrutura de dados

Cada trecho é guardado no ChromaDB com um identificador derivado do conteúdo, o texto original e metadados com o nome do arquivo e número do trecho. Os dados persistem na pasta `dados_vetoriais/`. Use **Apagar base vetorial** na barra lateral para remover os materiais indexados.

## Limitações

- PDFs digitalizados como imagem precisam de OCR, que não está incluído.
- A qualidade depende do texto dos documentos e dos modelos selecionados.
- O modelo pode errar; confira as fontes recuperadas antes de usar uma resposta.
- Esta versão foi preparada sem vídeo demonstrativo.

## Referências técnicas

- [API de embeddings do Ollama](https://docs.ollama.com/capabilities/embeddings)
- [API do Ollama](https://docs.ollama.com/api)
- [Guia de uso do ChromaDB](https://docs.trychroma.com/docs/overview/getting-started)
- [Documentação do Streamlit file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)

