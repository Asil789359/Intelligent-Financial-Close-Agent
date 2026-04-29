# Intelligent Financial Close Agent

An AI-powered financial close automation system for SAP FI/CO that enhances accuracy, compliance, and efficiency in financial closing processes.

## Features

- **Anomaly Detection**: ML-powered detection of unusual journal entries using Isolation Forest and Autoencoders
- **Auto-Reconciliation**: Intelligent account reconciliation with pattern matching
- **Compliance Risk Flagging**: Real-time identification of potential compliance issues
- **Correction Suggestions**: AI-driven recommendations for journal entry corrections
- **SAP S/4HANA Integration**: Seamless connectivity with SAP Finance modules

## Architecture

```
├── src/
│   ├── core/                    # Core business logic
│   │   ├── anomaly_detector.py  # ML anomaly detection
│   │   ├── reconciliation.py   # Auto-reconciliation engine
│   │   ├── compliance.py        # Compliance risk assessment
│   │   └── corrections.py       # Correction suggestions
│   ├── integration/            # SAP integration layer
│   │   ├── sap_connector.py    # SAP S/4HANA connector
│   │   └── data_models.py      # Data models and schemas
│   ├── ml/                     # Machine learning components
│   │   ├── isolation_forest.py # Isolation Forest implementation
│   │   ├── autoencoder.py      # Autoencoder models
│   │   └── feature_engineering.py # Feature extraction
│   ├── api/                    # REST API endpoints
│   │   ├── routes.py           # API routes
│   │   └── middleware.py       # API middleware
│   └── utils/                  # Utilities
│       ├── logging.py          # Logging configuration
│       └── config.py           # Configuration management
├── tests/                      # Test suite
├── docs/                       # Documentation
├── frontend/                   # Web dashboard (optional)
└── requirements.txt            # Python dependencies
```

## Tech Stack

- **Backend**: Python 3.9+, FastAPI
- **ML Libraries**: scikit-learn, TensorFlow/PyTorch, pandas, numpy
- **SAP Integration**: pyrfc, SAPConnector
- **Database**: PostgreSQL (configurable)
- **API**: RESTful API with OpenAPI documentation
- **Testing**: pytest, unittest

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure SAP connection:
   ```bash
   cp config/sap_config.example.yaml config/sap_config.yaml
   # Edit sap_config.yaml with your SAP credentials
   ```

3. Run the application:
   ```bash
   python src/main.py
   ```

## Configuration

The system uses YAML configuration files in the `config/` directory:
- `sap_config.yaml`: SAP S/4HANA connection settings
- `ml_config.yaml`: ML model parameters
- `app_config.yaml`: Application settings

## API Documentation

Once running, visit `http://localhost:8000/docs` for interactive API documentation.

## License

MIT License - see LICENSE file for details.
