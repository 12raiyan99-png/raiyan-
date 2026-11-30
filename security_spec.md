# Raiyan AI Firestore Security Specification

## 1. Data Invariants
1. **Strict Ownership**: Every document in `users`, `conversations`, `messages`, `notes`, `tasks`, `reminders`, `memories`, and `agentRuns` belongs to a single verified user (`request.auth.uid == ownerId` and `request.auth.token.email_verified == true`).
2. **Master Gate Relational Sync**: Every message in `/conversations/{conversationId}/messages/{messageId}` must verify that the parent `/conversations/{conversationId}` document exists and is owned by `request.auth.uid`.
3. **Immutable Ownership & Creation Time**: `ownerId`, `conversationId`, and `createdAt` can never be changed after creation.
4. **Temporal Integrity**: `createdAt` and `updatedAt` must equal `request.time`.
5. **Path Variable Hardening**: Single-document operations validate ID format (`^[a-zA-Z0-9_\-]+$`, max 128 chars).
6. **Zero Shadow Fields & Terminal Locking**: Strict `hasAll` and `hasOnly` key checks on create, `affectedKeys().hasOnly(...)` on update actions, bounded arrays (`steps.size() <= 20`), and terminal-state locking on `agentRuns` once `status` is `'completed'` or `'cancelled'`.
7. **Consent-Bound Memory**: `memories` entries require `approvedByUser == true` on create.

## 2. Dirty Dozen Attack Payloads (All Must Return PERMISSION_DENIED)
1. **Unauthenticated read**: `GET /notes/n1` with `auth = null`.
2. **Unverified email write**: `CREATE /notes/n1` with `email_verified: false`.
3. **Cross-user read**: `GET /agentRuns/r1` where `resource.data.ownerId != auth.uid`.
4. **Cross-user list without filter**: `LIST /memories` with no `ownerId == auth.uid` query filter.
5. **Identity spoofing on create**: `CREATE /tasks/t1` with `ownerId: "victim-uid"`.
6. **Ghost/shadow field injection**: `CREATE /notes/n1` with extra `isAdmin: true` field.
7. **Owner mutation on update**: `UPDATE /agentRuns/r1` attempting to change `ownerId`.
8. **Timestamp forgery**: `CREATE /reminders/r1` with client-supplied past `createdAt`.
9. **ID poisoning**: `CREATE /memories/${"a".repeat(300)}` exceeding 128 chars.
10. **Unapproved memory injection**: `CREATE /memories/m1` with `approvedByUser: false`.
11. **Terminal state bypass**: `UPDATE /agentRuns/r1` where existing `status == 'completed'`.
12. **Unbounded array injection**: `CREATE /agentRuns/r1` with `steps` array length > 20.
