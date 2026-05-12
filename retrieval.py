def search(query, documents):

    results = []

    query = query.lower()

    for doc in documents:

        if any(word in doc.lower() for word in query.split()):

            results.append(doc)

    return results[:5]


# TEST
documents = [
    "Patient has fever and headache",
    "High blood pressure detected",
    "Patient has cough and cold"
]

query = "fever cough"

print(search(query, documents))