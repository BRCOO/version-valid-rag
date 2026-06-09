param(
  [string]$Python = "python",
  [string]$IndexUrl = "https://pypi.org/simple"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$VenvRoot = Join-Path $Root ".venvs"
$PydanticEnv = Join-Path $VenvRoot "pydantic-2.5"
$OpenAIEnv = Join-Path $VenvRoot "openai-1.40"
$LangChainEnv = Join-Path $VenvRoot "langchain-0.2"
$FastAPIEnv = Join-Path $VenvRoot "fastapi-0.115"
$PandasEnv = Join-Path $VenvRoot "pandas-2.2"
$SQLAlchemyEnv = Join-Path $VenvRoot "sqlalchemy-2.0"
$SklearnEnv = Join-Path $VenvRoot "sklearn-1.4"
$PytestEnv = Join-Path $VenvRoot "pytest-8.0"
$HTTPXEnv = Join-Path $VenvRoot "httpx-0.28"
$PolarsEnv = Join-Path $VenvRoot "polars-1.0"
$NumPyEnv = Join-Path $VenvRoot "numpy-2.0"
$MatplotlibEnv = Join-Path $VenvRoot "matplotlib-3.8"

New-Item -ItemType Directory -Force -Path $VenvRoot | Out-Null

if (-not (Test-Path (Join-Path $PydanticEnv "Scripts\python.exe"))) {
  & $Python -m venv $PydanticEnv
}

$EnvPython = Join-Path $PydanticEnv "Scripts\python.exe"
& $EnvPython -m pip install --index-url $IndexUrl --upgrade pip
& $EnvPython -m pip install --index-url $IndexUrl "pydantic==2.5.*"

if (-not (Test-Path (Join-Path $OpenAIEnv "Scripts\python.exe"))) {
  & $Python -m venv $OpenAIEnv
}

$OpenAIPython = Join-Path $OpenAIEnv "Scripts\python.exe"
& $OpenAIPython -m pip install --index-url $IndexUrl --upgrade pip
& $OpenAIPython -m pip install --index-url $IndexUrl "openai==1.40.*" "httpx<0.28"

if (-not (Test-Path (Join-Path $LangChainEnv "Scripts\python.exe"))) {
  & $Python -m venv $LangChainEnv
}

$LangChainPython = Join-Path $LangChainEnv "Scripts\python.exe"
& $LangChainPython -m pip install --index-url $IndexUrl --upgrade pip
& $LangChainPython -m pip install --index-url $IndexUrl "langchain==0.2.*" "langchain-openai==0.1.*" "langchain-community==0.2.*" "faiss-cpu"

if (-not (Test-Path (Join-Path $FastAPIEnv "Scripts\python.exe"))) {
  & $Python -m venv $FastAPIEnv
}

$FastAPIPython = Join-Path $FastAPIEnv "Scripts\python.exe"
& $FastAPIPython -m pip install --index-url $IndexUrl --upgrade pip
& $FastAPIPython -m pip install --index-url $IndexUrl "fastapi==0.115.*" "pydantic==2.5.*" "httpx<0.28" "python-multipart"

if (-not (Test-Path (Join-Path $PandasEnv "Scripts\python.exe"))) {
  & $Python -m venv $PandasEnv
}

$PandasPython = Join-Path $PandasEnv "Scripts\python.exe"
& $PandasPython -m pip install --index-url $IndexUrl --upgrade pip
& $PandasPython -m pip install --index-url $IndexUrl "pandas==2.2.*" "pyarrow"

if (-not (Test-Path (Join-Path $SQLAlchemyEnv "Scripts\python.exe"))) {
  & $Python -m venv $SQLAlchemyEnv
}

$SQLAlchemyPython = Join-Path $SQLAlchemyEnv "Scripts\python.exe"
& $SQLAlchemyPython -m pip install --index-url $IndexUrl --upgrade pip
& $SQLAlchemyPython -m pip install --index-url $IndexUrl "SQLAlchemy==2.0.*"

if (-not (Test-Path (Join-Path $SklearnEnv "Scripts\python.exe"))) {
  & $Python -m venv $SklearnEnv
}

$SklearnPython = Join-Path $SklearnEnv "Scripts\python.exe"
& $SklearnPython -m pip install --index-url $IndexUrl --upgrade pip
& $SklearnPython -m pip install --index-url $IndexUrl "scikit-learn==1.4.*" "numpy" "pandas==2.2.*"

if (-not (Test-Path (Join-Path $PytestEnv "Scripts\python.exe"))) {
  & $Python -m venv $PytestEnv
}

$PytestPython = Join-Path $PytestEnv "Scripts\python.exe"
& $PytestPython -m pip install --index-url $IndexUrl --upgrade pip
& $PytestPython -m pip install --index-url $IndexUrl "pytest==8.0.*"

if (-not (Test-Path (Join-Path $HTTPXEnv "Scripts\python.exe"))) {
  & $Python -m venv $HTTPXEnv
}

$HTTPXPython = Join-Path $HTTPXEnv "Scripts\python.exe"
& $HTTPXPython -m pip install --index-url $IndexUrl --upgrade pip
& $HTTPXPython -m pip install --index-url $IndexUrl "httpx==0.28.*"

if (-not (Test-Path (Join-Path $PolarsEnv "Scripts\python.exe"))) {
  & $Python -m venv $PolarsEnv
}

$PolarsPython = Join-Path $PolarsEnv "Scripts\python.exe"
& $PolarsPython -m pip install --index-url $IndexUrl --upgrade pip
& $PolarsPython -m pip install --index-url $IndexUrl "polars==1.0.*" "pyarrow"

if (-not (Test-Path (Join-Path $NumPyEnv "Scripts\python.exe"))) {
  & $Python -m venv $NumPyEnv
}

$NumPyPython = Join-Path $NumPyEnv "Scripts\python.exe"
& $NumPyPython -m pip install --index-url $IndexUrl --upgrade pip
& $NumPyPython -m pip install --index-url $IndexUrl "numpy==2.0.*"

if (-not (Test-Path (Join-Path $MatplotlibEnv "Scripts\python.exe"))) {
  & $Python -m venv $MatplotlibEnv
}

$MatplotlibPython = Join-Path $MatplotlibEnv "Scripts\python.exe"
& $MatplotlibPython -m pip install --index-url $IndexUrl --upgrade pip
& $MatplotlibPython -m pip install --index-url $IndexUrl "matplotlib==3.8.*"

$Config = @(
  [ordered]@{
    env_id = "pydantic-2.5"
    package = "pydantic"
    version = "2.5"
    python_executable = $EnvPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "openai-python-1.40"
    package = "openai-python"
    version = "1.40"
    python_executable = $OpenAIPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "langchain-0.2"
    package = "langchain"
    version = "0.2"
    python_executable = $LangChainPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "fastapi-0.115"
    package = "fastapi"
    version = "0.115"
    python_executable = $FastAPIPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "pandas-2.2"
    package = "pandas"
    version = "2.2"
    python_executable = $PandasPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "sqlalchemy-2.0"
    package = "sqlalchemy"
    version = "2.0"
    python_executable = $SQLAlchemyPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "sklearn-1.4"
    package = "scikit-learn"
    version = "1.4"
    python_executable = $SklearnPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "pytest-8.0"
    package = "pytest"
    version = "8.0"
    python_executable = $PytestPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "httpx-0.28"
    package = "httpx"
    version = "0.28"
    python_executable = $HTTPXPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "polars-1.0"
    package = "polars"
    version = "1.0"
    python_executable = $PolarsPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "numpy-2.0"
    package = "numpy"
    version = "2.0"
    python_executable = $NumPyPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  },
  [ordered]@{
    env_id = "matplotlib-3.8"
    package = "matplotlib"
    version = "3.8"
    python_executable = $MatplotlibPython.Replace("\", "/")
    notes = "Created by scripts/create_validation_envs.ps1"
  }
)

$ConfigPath = Join-Path $Root "data\version_rag\environments.local.json"
$Config | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $ConfigPath -Encoding UTF8
Write-Output "Wrote $ConfigPath"
