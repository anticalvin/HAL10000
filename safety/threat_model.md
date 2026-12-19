# Threat model
Assets: chat history, attachments, credentials, model artifacts, device permissions, execution authority.
Trust boundaries: user instructions vs retrieved text; generated code vs parent page; private registry vs public Pages; microphone vs browser provider.
Threats: indirect injection, fabricated evidence, unauthorized network calls, secret leakage, sandbox escape, resource exhaustion, unsafe advice, emotional manipulation, compromised weights.
Controls: deny-by-default tool authorization, isolated code execution, explicit microphone consent, cancellation, artifact hashes, independent review. Existing controls must be tested, not assumed effective.
