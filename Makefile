.PHONY: mlflow mlflow-stop

.PHONY: mlflow mlflow-stop

mlflow:
	@if ! pgrep -f '[m]lflow server.*--port 5000' >/dev/null; then \
		nohup mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 > mlflow.log 2>&1 & \
		echo "MLflow server started."; \
	else \
		echo "MLflow server is already running."; \
	fi

mlflow-stop:
	@pkill -f '[m]lflow server.*--port 5000' || true
	@echo "MLflow server stopped."

