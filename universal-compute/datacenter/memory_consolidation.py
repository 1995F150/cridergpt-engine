"""Prepare reviewed, nonpersonal memory-derived examples for shared training."""
import hashlib
import json
import unicodedata

ALLOWED={"curated_knowledge","verified_correction","public_project_documentation"}

def prepare(records, verify_approval):
    """Approval callback must verify trusted provenance and exact content digest.
    Never pass raw ai_memory, profiles, preferences or chat exports here.
    Returns examples and aggregate rejection counts, without logging raw records.
    """
    accepted=[]
    rejected={}
    seen=set()
    for row in records:
        reason=None
        if row.get("source") not in ALLOWED or row.get("scope")!="shared":
            reason="restricted_source"
        elif row.get("contains_personal_data") is not False or row.get("training_authorized") is not True:
            reason="restricted_content"
        else:
            text=row.get("text")
            if not isinstance(text,str) or not text.strip() or len(text)>32000:
                reason="invalid_text"
            else:
                digest=hashlib.sha256(text.encode("utf-8")).hexdigest()
                if verify_approval(row,digest) is not True:
                    reason="unverified_approval"
                else:
                    normalized=" ".join(unicodedata.normalize("NFKC",text).casefold().split())
                    key=hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    if key in seen:
                        reason="duplicate"
                    else:
                        seen.add(key)
                        accepted.append({"text":text,"source":row["source"],"sha256":digest})
        if reason:
            rejected[reason]=rejected.get(reason,0)+1
    return accepted,rejected

INTERVALS_SECONDS={"classify":3600,"prepare":21600,"train":43200,"evaluate":86400,"review":604800}
