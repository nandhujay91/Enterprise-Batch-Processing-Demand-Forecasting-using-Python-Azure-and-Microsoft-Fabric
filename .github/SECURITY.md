
# Security Policy

## Supported Versions

Security updates will be applied to the latest maintained version of this project.

## Reporting a Vulnerability

If you discover a security vulnerability, please report it privately.

Do not disclose vulnerabilities publicly before they have been investigated.

Please include:

- Description of the vulnerability.
- Steps to reproduce.
- Potential impact.
- Relevant logs or evidence, without exposing secrets or personal data.

## Security Practices

This project follows these security principles:

- Never commit credentials, API keys or access tokens.
- Store secrets in environment variables or Azure Key Vault.
- Use least-privilege access for cloud resources.
- Validate and sanitize external data.
- Keep dependencies updated.
- Review CI/CD permissions and deployment credentials.
- Avoid exposing sensitive customer or transaction information in logs.

## Scope

Security considerations cover:

- Python application code.
- Data ingestion and transformation pipelines.
- Azure resources.
- Microsoft Fabric resources.
- CI/CD workflows.
- Data storage and access controls.
