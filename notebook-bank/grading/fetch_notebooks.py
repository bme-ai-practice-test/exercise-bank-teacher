"""Step 1 (has GRADE_TOKEN): download each student's notebook into submissions/.
Runs NO student code. Environment: GRADE_TOKEN, ORG, REPO_PREFIX, optional NOTEBOOK, SUBMISSIONS_DIR."""
import json
import os
import urllib.error
import urllib.request

API = "https://api.github.com"


def api_get(url, token, raw=False):
    accept = "application/vnd.github.raw" if raw else "application/vnd.github+json"
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
    })
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def list_org_repos(org, token):
    names, page = [], 1
    while True:
        data = json.loads(api_get(f"{API}/orgs/{org}/repos?per_page=100&page={page}", token) or b"[]")
        if not data:
            return names
        names += [r["name"] for r in data]
        page += 1


def select_student_repos(names, prefix):
    return sorted(n for n in names if n.startswith(prefix))


def main():
    token = os.environ["GRADE_TOKEN"]
    org = os.environ["ORG"]
    prefix = os.environ["REPO_PREFIX"]
    nb_name = os.environ.get("NOTEBOOK", "hw38_exercise_bank.ipynb")
    out = os.environ.get("SUBMISSIONS_DIR", "submissions")
    os.makedirs(out, exist_ok=True)

    submitted, missing = [], []
    for repo in select_student_repos(list_org_repos(org, token), prefix):
        data = api_get(f"{API}/repos/{org}/{repo}/contents/{nb_name}", token, raw=True)
        if data is None:
            missing.append(repo)
            continue
        with open(os.path.join(out, f"{repo}.ipynb"), "wb") as f:
            f.write(data)
        submitted.append(repo)
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"submitted": submitted, "missing": missing}, f, indent=2)
    print(f"downloaded {len(submitted)}, missing {len(missing)}")


if __name__ == "__main__":
    main()
