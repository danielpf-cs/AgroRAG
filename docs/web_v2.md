# AgroRAG — Interface V2

Esta atualização substitui os três arquivos estáticos em src/agrorag/web/static, atualiza os testes web e não altera a API, o retrieval, os modelos, a configuração congelada ou a infraestrutura.

## Uso
- Fontes: painel recolhível, com alternância entre chunks citados e todos os recuperados.
- Citações: selecione uma referência para abrir o painel e localizar o respectivo chunk.
- Modo escuro: preferência armazenada localmente no navegador.
- Ctrl/Cmd + Enter: consultar; Ctrl/Cmd + K: focar o campo de pergunta.
- Copiar ou exportar a resposta em Markdown, com as evidências disponíveis.
- Histórico limitado à sessão da página.

## Instalação
Na raiz do repositório, extraia o ZIP e rode:
```bash
uv run ruff check .
uv run mypy src
uv run pytest -q
```
Atualize o navegador com Ctrl+Shift+R. Se a aplicação ainda não estiver rodando, inicie a factory web com as variáveis de ambiente já configuradas:
```bash
uv run uvicorn agrorag.web.app:create_web_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

## Validação e limites
Os três testes HTTP da interface e os dez testes de regressão da API passaram em ambiente de teste. A sintaxe JS e as interações principais também foram verificadas com DOM simulado. O layout não foi renderizado em navegador real neste ambiente; confirme desktop e mobile no seu navegador.
Não há streaming simulado nem links inventados para PDFs. O backend fornece IDs, páginas e trechos, não arquivos ou URLs. Nenhuma dependência nova.
