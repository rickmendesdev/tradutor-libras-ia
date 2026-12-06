# Gestta — Tradutor de Libras com Inteligência Artificial

## 1. Sobre o projeto

O **Gestta** é uma aplicação web capaz de reconhecer sinais de Libras em tempo real por meio de uma câmera, utilizando inteligência artificial (MediaPipe + rede neural LSTM em TensorFlow/Keras), e traduzi-los para textos e áudio em português.

O sistema segue uma arquitetura cliente-servidor composta por:

* **Frontend:** interface web (`HTML`, `CSS` e `JavaScript`) que captura o vídeo da webcam, exibe as traduções e reproduz síntese de voz.
* **Backend:** API e servidor **WebSocket** em **FastAPI** (executado via Uvicorn) que processa os *frames*, extrai *landmarks* das mãos e pose, e realiza a inferência do modelo treinado.
* **Banco de Dados:** **PostgreSQL** (`learning_db`), executado via **Docker** (ou instalado localmente), responsável por armazenar os sinais cadastrados e registrar o histórico de reconhecimentos.

---

## 2. Estrutura do projeto

Abaixo está a organização geral das principais pastas e arquivos do projeto:

| Pasta/Arquivo | Função |
|---|---|
| `backend/` | Contém a API FastAPI, rotas WebSocket (`app.py`) e a lógica de processamento de sinais em tempo real. |
| `frontend/` | Contém a interface web da aplicação (`tradutor.html`, estilos e scripts de captura/comunicação). |
| `modelos/` | Armazena os arquivos dos modelos treinados (`modelo_libras.keras`, `acoes.json` e modelos `.task` do MediaPipe). |
| `database.py` | Realiza a conexão com o PostgreSQL e contém as funções de consulta e registro de histórico. |
| `landmarks.py` | Extrai e normaliza os pontos de referência (mãos e ombros) a partir dos *frames* da câmera. |
| `coletar_dados.py` | Script utilizado na etapa de coleta de sequências de movimentos para dataset. |
| `multiplicar_dados.py` | Script para aumento de dados (*data augmentation*) das sequências coletadas. |
| `treinar_modelo.py` | Utilizado para treinar a rede neural LSTM com os dados processados. |
| `teste_camera.py` | Permite testar o funcionamento da webcam localmente. |
| `testar_banco.py` | Verifica a conexão entre o Python e o PostgreSQL. |
| `testar_historico.py` | Testa a gravação e leitura de registros na tabela `historico_learning`. |
| `requirements.txt` | Lista todas as dependências Python necessárias para o projeto. |
| `docker-compose.yml` | Orquestra o contêiner do banco de dados PostgreSQL (`learning_db`). |
| `.env` | Guarda as variáveis de ambiente e credenciais de acesso ao banco de dados (não versionado). |
| `.gitignore` | Define arquivos e pastas ignorados pelo Git (`.venv`, `.env`, `__pycache__`, etc.). |

---

## 3. Pré-requisitos

Antes de executar o projeto, certifique-se de ter instalado:

* **Python 3.12** (recomendado para compatibilidade com TensorFlow e MediaPipe)
* **Docker** e **Docker Compose** (para subir o banco de dados PostgreSQL) — *ou PostgreSQL instalado localmente*
* **Visual Studio Code** (opcional, com extensão *Live Server*) e **Git**

---

## 4. Baixando o projeto

Clone o repositório e acesse a pasta principal:

```powershell
git clone https://github.com/rickmendesdev/tradutor-libras-ia.git
cd tradutor-libras-ia
```

---

## 5. Configurando as variáveis de ambiente (`.env`)

Crie um arquivo `.env` na raiz do projeto com os parâmetros de acesso ao banco de dados PostgreSQL:

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=learning_db
DB_USER=postgres
DB_PASSWORD=sua_senha
```

> **Importante:** nunca compartilhe o arquivo `.env` nem o envie para o GitHub.

---

## 6. Configurando o ambiente Python

Para evitar conflitos entre versões do Python e bibliotecas de outros projetos, utilize um ambiente virtual chamado `.venv`.

### 6.1. Criando e ativando o ambiente virtual

Crie o ambiente virtual com Python 3.12:

```powershell
py -3.12 -m venv .venv
```

No **PowerShell**, libere a execução de scripts na sessão atual e ative o ambiente:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Após a ativação, deverá aparecer `(.venv)` no início da linha do terminal. *(Caso utilize o Prompt de Comando `cmd`, ative com `.venv\Scripts\activate.bat`.)*

### 6.2. Instalando as dependências

Com o ambiente virtual ativo, atualize o `pip` e instale todas as bibliotecas listadas no `requirements.txt`:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

As principais bibliotecas instaladas incluem: **FastAPI**, **Uvicorn**, **WebSockets**, **TensorFlow**, **MediaPipe**, **OpenCV**, **NumPy**, **Psycopg** e **Python-dotenv**.

---

## 7. Subindo o Banco de Dados (Docker) e Executando o Sistema

### 7.1. Iniciando o PostgreSQL com Docker

Na raiz do projeto, suba o contêiner do banco de dados:

```powershell
docker compose up -d
```

*(Caso você já utilize o PostgreSQL instalado diretamente na máquina, pule este comando e apenas garanta que o serviço do banco esteja ativo e configurado no `.env`.)*

### 7.2. Iniciando o Backend e o Frontend

Abra **dois terminais** na raiz do projeto, ambos com o ambiente virtual `(.venv)` ativado:

**Terminal 1 — Servidor Backend (FastAPI + WebSocket):**

```powershell
python -m uvicorn backend.app:app --reload
```

**Terminal 2 — Servidor Frontend:**

```powershell
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Em seguida, abra o navegador e acesse:

```text
http://127.0.0.1:5500/tradutor.html
```

---

## 8. Estrutura do Banco de Dados (`learning_db`)

O sistema utiliza o banco `learning_db` no PostgreSQL com duas tabelas principais no schema `public`:

* **`sinais`**: armazena os sinais cadastrados (`id`, `nome`, `texto_voz`).
* **`historico_learning`**: registra cada reconhecimento realizado (`id`, `sinal_id`, `data_hora`).

### Sinais contemplados nesta etapa

`medo`, `amor`, `felicidade`, `inveja`, `tristeza`, `raiva`, `ansiedade`, `empatia`, `nojo` e `vergonha`.

Para consultar os registros diretamente no PostgreSQL / pgAdmin:

```sql
SELECT
    h.id,
    s.nome,
    s.texto_voz,
    h.data_hora
FROM public.historico_learning h
JOIN public.sinais s
    ON h.sinal_id = s.id
ORDER BY h.data_hora DESC;
```

---

## 9. Scripts de diagnóstico e testes

Caso precise validar cada componente isoladamente (com o `.venv` ativo):

* **Testar conexão com o PostgreSQL:**
  ```powershell
  python testar_banco.py
  ```
* **Testar registro no histórico:**
  ```powershell
  python testar_historico.py
  ```
* **Testar captura da webcam:**
  ```powershell
  python teste_camera.py
  ```
  *(Pressione `Q` na janela de vídeo para encerrar.)*

---

## 10. Observações importantes

* **Consistência de ambiente:** sempre ative o ambiente virtual `.venv` nos dois terminais (backend e frontend) antes de rodar os comandos.
* **Enquadramento e iluminação:** para maior precisão do MediaPipe e do modelo LSTM, mantenha o tronco, ombros e mãos bem visíveis e em ambiente iluminado.
* **Segurança:** mantenha o arquivo `.env` e a pasta `.venv` fora do GitHub.

---

**Projeto:** Gestta — Tradutor de Libras com Inteligência Artificial  
**Tecnologias:** Python 3.12, FastAPI, WebSockets, TensorFlow/Keras, MediaPipe, OpenCV, PostgreSQL e Docker.