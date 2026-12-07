from app import validation, topo_tests

if __name__ == "__main__":
    results = [validation(), topo_tests()]
    for result in results:
        print(result.to_string(index=False))
    total = sum(len(r) for r in results)
    passed = sum(int(r["Réussi"].sum()) for r in results)
    print(f"{passed}/{total} tests réussis")
    if passed != total:
        raise SystemExit(1)
