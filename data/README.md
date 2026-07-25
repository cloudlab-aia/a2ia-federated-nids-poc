# Local data directory

Place this CICIDS2017 flow CSV in this directory:

```text
Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

The revised PoC takes both `BENIGN` and DDoS rows from this same capture. This
avoids the original perfect association between capture day and class label.
The program creates disjoint client and test partitions from stable source-row
identifiers and stops if the cleaned file is too small for the configured
partition sizes.

The dataset is intentionally not redistributed. Obtain it from the original
source, comply with its terms, and cite CICIDS2017 in derived work.
